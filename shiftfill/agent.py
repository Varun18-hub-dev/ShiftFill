"""The open-shift agent.

  cancellation text --(model)--> which shift --(code)--> hard-rule filter
      --(model + notes)--> ranked replacements --(model)--> draft text
      --(coordinator)--> approve / reject   (nothing is sent without approval)

Guardrails: the model only chooses from IDs that code gave it. Any other ID is rejected,
fed back once, and if it still fails the case goes to a human.
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path

from . import rules
from .llm import Usage

# ------------------------------------------------------------------ prompts

PARSE_SYSTEM = """You read a caregiver's cancellation text and decide which of their upcoming shifts it is about.
Reply with JSON only: {"shift_id": "<one id from the list, or null if it is unclear>"}"""

RANK_SYSTEM = """You are the scheduling assistant at a home-care agency. A caregiver cancelled a shift.
Every candidate below already passes the hard rules (skills, availability, hours, distance).
Rank the best replacements using the coordinator playbook and the notes.
Reply with JSON only: {"ranking": ["<id>", "<id>", "<id>"], "reason": "<one or two sentences>"}
Use only IDs from the candidate list. Best first."""

DRAFT_SYSTEM = """Write a short, friendly SMS asking a caregiver to cover an open shift.
Include the day, date and time and the neighbourhood distance. Do not include the client's full name,
address or health details. Under 300 characters. Reply with JSON only: {"sms": "<text>"}"""


# ------------------------------------------------------------------ helpers

def upcoming_shifts(world: dict, caregiver_id: str, after: datetime) -> list[dict]:
    out = []
    for s in world["shifts"]:
        if s["caregiver_id"] != caregiver_id:
            continue
        if datetime.fromisoformat(f"{s['date']}T{s['start']}") <= after:
            continue
        out.append(s)
    return sorted(out, key=lambda s: (s["date"], s["start"]))


def shift_line(world: dict, s: dict) -> str:
    d = date.fromisoformat(s["date"])
    return f"{s['id']}: {d:%A %d %b} {s['start']}-{s['end']} with {world['clients_by_id'][s['client_id']]['name']}"


def candidate_line(c: dict) -> str:
    ot = "OVERTIME" if c["overtime"] else "no overtime"
    return (f"{c['id']} | {c['name']} | worked with client before: {'yes' if c['worked_with_client'] else 'no'} | "
            f"{c['miles']} mi | {c['hours_after']:.0f}h this week after this shift ({ot}) | "
            f"reliability {c['reliability']:.2f} | speaks {', '.join(c['languages'])}")


# ------------------------------------------------------------------ model steps

def find_shift(model, world, case, usage: Usage) -> tuple[str | None, dict]:
    sent = datetime.fromisoformat(case["sent_at"])
    options = upcoming_shifts(world, case["caregiver_id"], sent)
    ids = {s["id"] for s in options}
    user = (f"Text received {sent:%A %d %b %Y, %H:%M}:\n\"{case['message']}\"\n\n"
            f"This caregiver's upcoming shifts:\n" + "\n".join(shift_line(world, s) for s in options))
    out, u = model.chat_json(PARSE_SYSTEM, user, max_tokens=60)
    usage.add(u)
    sid = out.get("shift_id")
    trace = {"options": sorted(ids), "model_reply": out}
    if sid in ids:
        return sid, trace
    trace["rejected"] = sid
    return None, trace


def rank(model, world, shift, candidates, notes, usage: Usage) -> tuple[list[str], dict]:
    valid = {c["id"] for c in candidates}
    client = world["clients_by_id"][shift["client_id"]]
    user = (f"{rules.POLICY}\n\nOpen shift: {shift_line(world, shift)}\n"
            f"Notes about this client: {notes or '(none)'}\n\nCandidates:\n"
            + "\n".join(candidate_line(c) for c in candidates))
    trace = {"attempts": []}
    for attempt in range(2):
        out, u = model.chat_json(RANK_SYSTEM, user, max_tokens=250)
        usage.add(u)
        raw = out.get("ranking") if isinstance(out.get("ranking"), list) else []
        bad = [x for x in raw if x not in valid]
        good = list(dict.fromkeys(x for x in raw if x in valid))
        trace["attempts"].append({"reply": out, "invalid_ids": bad})
        if good and not bad:
            return good[:3], {**trace, "reason": out.get("reason", "")}
        if good:  # some valid, some invented: keep the valid ones, record the violation
            return good[:3], {**trace, "reason": out.get("reason", "")}
        user += (f"\n\nYour previous answer {json.dumps(raw)} used IDs that are not candidates. "
                 f"Choose only from: {', '.join(sorted(valid))}.")
    return [], trace


def draft_sms(model, world, shift, cand: dict, usage: Usage) -> str:
    d = date.fromisoformat(shift["date"])
    user = (f"Caregiver first name: {cand['name'].split()[0]}\n"
            f"Shift: {d:%A %d %b}, {shift['start']}-{shift['end']}, about {cand['miles']} miles from their home.\n"
            f"Client: an existing agency client.")
    out, u = model.chat_json(DRAFT_SYSTEM, user, max_tokens=150)
    usage.add(u)
    return str(out.get("sms") or out.get("_raw") or "").strip()


# ------------------------------------------------------------------ pipeline

def run_case(model, world: dict, case: dict) -> dict:
    """Run the whole pipeline on one cancellation. Returns a proposal for the coordinator."""
    usage = Usage()
    res = {"case_id": case["case_id"], "status": "proposed"}
    sid, t_parse = find_shift(model, world, case, usage)
    res["shift_id"], res["parse_trace"] = sid, t_parse
    if sid is None:
        return {**res, "status": "escalate", "why": "could not tell which shift the text is about", "usage": usage}
    shift = next(s for s in world["shifts"] if s["id"] == sid)
    candidates, excluded = rules.filter_candidates(world, shift)
    res["n_candidates"], res["excluded"] = len(candidates), excluded
    if not candidates:
        return {**res, "status": "escalate", "why": "no caregiver passes the hard rules", "usage": usage}
    ranking, t_rank = rank(model, world, shift, candidates, case.get("notes", ""), usage)
    res["ranking"], res["rank_trace"] = ranking, t_rank
    if not ranking:
        return {**res, "status": "escalate", "why": "model gave no valid candidate", "usage": usage}
    top = next(c for c in candidates if c["id"] == ranking[0])
    res["sms"] = draft_sms(model, world, shift, top, usage)
    res["usage"] = usage
    return res


# ------------------------------------------------------------------ baseline (no model)

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
PARTS = {"morning": "08:00", "afternoon": "13:00", "evening": "18:00"}


def rules_find_shift(world, case) -> str | None:
    """Keyword baseline: day word + part of day / time / client name."""
    sent = datetime.fromisoformat(case["sent_at"])
    options = upcoming_shifts(world, case["caregiver_id"], sent)
    msg = case["message"].lower()
    day = None
    if "tomorrow" in msg:
        day = (sent.date().toordinal() + 1)
    else:
        for i, name in enumerate(DAYS):
            if name in msg:
                ahead = (i - sent.weekday()) % 7 or 7
                day = sent.date().toordinal() + ahead
    if day is not None:
        options = [s for s in options if date.fromisoformat(s["date"]).toordinal() == day]
    for part, start in PARTS.items():
        if part in msg:
            options = [s for s in options if s["start"] == start] or options
    m = re.search(r"\b(\d{1,2})(am|pm)\b", msg)
    if m:
        h = int(m.group(1)) % 12 + (12 if m.group(2) == "pm" else 0)
        options = [s for s in options if int(s["start"][:2]) == h] or options
    named = [s for s in options if world["clients_by_id"][s["client_id"]]["name"].split()[-1].lower() in msg]
    options = named or options
    return options[0]["id"] if options else None


def run_case_rules(world: dict, case: dict) -> dict:
    res = {"case_id": case["case_id"], "status": "proposed", "usage": Usage()}
    sid = rules_find_shift(world, case)
    res["shift_id"] = sid
    if sid is None:
        return {**res, "status": "escalate", "why": "no matching shift"}
    shift = next(s for s in world["shifts"] if s["id"] == sid)
    candidates, excluded = rules.filter_candidates(world, shift)
    res["n_candidates"], res["excluded"] = len(candidates), excluded
    if not candidates:
        return {**res, "status": "escalate", "why": "no caregiver passes the hard rules"}
    ranked = sorted(candidates, key=rules.structured_score, reverse=True)
    res["ranking"] = [c["id"] for c in ranked[:3]]
    d = date.fromisoformat(shift["date"])
    top = ranked[0]
    res["sms"] = (f"Hi {top['name'].split()[0]}, can you cover a shift on {d:%a %d %b}, "
                  f"{shift['start']}-{shift['end']}? About {top['miles']} mi from you. Reply YES or NO.")
    return res


# ------------------------------------------------------------------ approval

class Outbox:
    """Nothing is sent until a coordinator approves. Approved texts are logged, not actually sent."""

    def __init__(self, path: str | Path = "results/outbox.jsonl"):
        self.path = Path(path)

    def decide(self, proposal: dict, approved: bool, coordinator: str = "coordinator") -> dict:
        rec = {"case_id": proposal["case_id"], "shift_id": proposal.get("shift_id"),
               "caregiver_id": (proposal.get("ranking") or [None])[0], "sms": proposal.get("sms"),
               "decision": "approved" if approved else "rejected", "by": coordinator,
               "at": datetime.now().isoformat(timespec="seconds")}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec
