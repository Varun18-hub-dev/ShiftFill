"""Hard rules and scoring. No model is involved here.

Hard rules decide who MAY take a shift. They run in plain code, so a model can never
assign a caregiver who is double-booked, unqualified, blocked or over their hours.

The coordinator playbook (POLICY) decides who SHOULD take it. Part of it reads only
structured data (continuity, distance, overtime, reliability); part of it depends on
free-text notes from the client or coordinator, which plain code cannot read.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta

MAX_DISTANCE_MILES = 25.0
BUFFER_MINUTES = 30
OVERTIME_HOURS = 40.0

POLICY = """Coordinator playbook for choosing a replacement (all candidates already pass the hard rules):
1. Continuity: prefer a caregiver who has worked with this client before (+3).
2. If the notes name a caregiver the client likes, strongly prefer them (+4).
3. If the notes say to avoid a caregiver, strongly avoid them (-6). They are allowed, but a last resort.
4. If the notes say the client prefers a language, prefer caregivers who speak it (+3).
5. Overtime: a caregiver who would go over 40 hours this week costs extra (-3). If the notes say the
   budget is tight, overtime costs much more (-6 instead of -3).
6. Distance: closer is better (-0.1 per mile).
7. Reliability: higher is better (+20 x (reliability - 0.9)).
Pick the caregiver with the highest total."""


def miles(a: dict, b: dict) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, [a["lat"], a["lon"], b["lat"], b["lon"]])
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))


def _span(shift: dict) -> tuple[datetime, datetime]:
    s = datetime.fromisoformat(f"{shift['date']}T{shift['start']}")
    e = datetime.fromisoformat(f"{shift['date']}T{shift['end']}")
    if e <= s:  # overnight visit, e.g. 23:00-01:00, ends the next day
        e += timedelta(days=1)
    return s, e


def hours(shift: dict) -> float:
    s, e = _span(shift)
    return (e - s).total_seconds() / 3600


def overlaps(a: dict, b: dict, buffer_min: int = BUFFER_MINUTES) -> bool:
    (s1, e1), (s2, e2) = _span(a), _span(b)
    gap = buffer_min * 60
    return (s1.timestamp() < e2.timestamp() + gap) and (s2.timestamp() < e1.timestamp() + gap)


def week_hours(world: dict, caregiver_id: str) -> float:
    return sum(hours(s) for s in world["shifts"] if s["caregiver_id"] == caregiver_id)


def check(world: dict, shift: dict, cg: dict) -> list[str]:
    """Return the hard-rule failures for giving `shift` to caregiver `cg` (empty list = allowed)."""
    client = world["clients_by_id"][shift["client_id"]]
    reasons = []
    if cg["id"] == shift["caregiver_id"]:
        reasons.append("is the caregiver who cancelled")
    needs = shift["needs"] if shift.get("needs") is not None else client["needs"]  # live requests carry their own
    missing = [s for s in needs if s not in cg["skills"]]
    if missing:
        reasons.append("missing skill: " + ", ".join(missing))
    if cg["id"] in client["blocked"]:
        reasons.append("blocked by client")
    if client["gender_required"] and cg["gender"] != client["gender_required"]:
        reasons.append(f"client requires a {'female' if client['gender_required'] == 'F' else 'male'} caregiver")
    if client["has_pets"] and cg["pet_allergy"]:
        reasons.append("pet allergy (client has pets)")
    d = miles(cg, client)
    if d > MAX_DISTANCE_MILES:
        reasons.append(f"too far ({d:.0f} mi > {MAX_DISTANCE_MILES:.0f})")
    for other in world["shifts"]:
        if other["caregiver_id"] == cg["id"] and other["id"] != shift["id"] and overlaps(other, shift):
            reasons.append(f"busy ({other['date']} {other['start']}-{other['end']})")
            break
    if week_hours(world, cg["id"]) + hours(shift) > cg["max_weekly_hours"]:
        reasons.append(f"over their weekly limit ({cg['max_weekly_hours']}h)")
    return reasons


def filter_candidates(world: dict, shift: dict) -> tuple[list[dict], dict[str, list[str]]]:
    """Split caregivers into allowed candidates (with features) and excluded ones (with reasons)."""
    client = world["clients_by_id"][shift["client_id"]]
    allowed, excluded = [], {}
    for cg in world["caregivers"]:
        why = check(world, shift, cg)
        if why:
            excluded[cg["id"]] = why
            continue
        after = week_hours(world, cg["id"]) + hours(shift)
        allowed.append({
            "id": cg["id"],
            "name": cg["name"],
            "worked_with_client": cg["id"] in client["past_caregivers"],
            "miles": round(miles(cg, client), 1),
            "hours_after": after,
            "overtime": after > OVERTIME_HOURS,
            "reliability": cg["reliability"],
            "languages": cg["languages"],
        })
    return allowed, excluded


def structured_score(c: dict) -> float:
    """The part of the playbook plain code can apply (no notes)."""
    s = 0.0
    if c["worked_with_client"]:
        s += 3
    if c["overtime"]:
        s -= 3
    s -= 0.1 * c["miles"]
    s += 20 * (c["reliability"] - 0.9)
    return s


def policy_score(c: dict, effects: dict) -> float:
    """Full playbook, including what the free-text notes mean. Used only to build gold answers."""
    s = structured_score(c)
    if effects.get("favorite") == c["id"]:
        s += 4
    if effects.get("avoid") == c["id"]:
        s -= 6
    lang = effects.get("language")
    if lang and lang in c["languages"]:
        s += 3
    if effects.get("budget_tight") and c["overtime"]:
        s -= 3  # total -6 with the structured -3
    return s


def acceptable(candidates: list[dict], effects: dict, tol: float = 0.25) -> list[str]:
    """Gold: every candidate within `tol` of the best playbook score."""
    if not candidates:
        return []
    scored = [(policy_score(c, effects), c["id"]) for c in candidates]
    best = max(s for s, _ in scored)
    return [cid for s, cid in sorted(scored, reverse=True) if s >= best - tol]
