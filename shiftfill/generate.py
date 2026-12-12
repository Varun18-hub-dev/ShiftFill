"""Generate a fake home-care agency week and open-shift cases. All data is synthetic.

python -m shiftfill.generate            # writes data/world.json, data/cases_dev.json, data/cases_test.json
python -m shiftfill.generate --train 400 --seed 101   # extra cases for training a small model later
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, datetime, timedelta
from pathlib import Path

from . import rules

WEEK_START = date(2027, 1, 11)  # a Monday
BLOCKS = [("08:00", "12:00"), ("13:00", "17:00"), ("18:00", "22:00")]
SKILLS = ["dementia", "hoyer_lift", "diabetes_care", "wound_care", "parkinsons"]
EXTRA_LANGS = ["Spanish", "Vietnamese", "Mandarin", "Tagalog"]
CENTER = (32.78, -96.80)  # Dallas, TX

FIRST_F = ["Maria", "Priya", "Linh", "Grace", "Aisha", "Rosa", "Mei", "Fatima", "Joy", "Elena", "Tanya", "Carmen",
           "Hannah", "Nia", "Sofia", "Ana", "Lena", "Divya", "Kim", "Olivia", "Isabel", "Ruth"]
FIRST_M = ["Carlos", "David", "Minh", "James", "Omar", "Luis", "Wei", "Samuel", "Marco", "Andre", "Tom", "Raj",
           "Kevin", "Jose", "Ben", "Victor", "Paul", "Eric"]
LAST = ["Garcia", "Nguyen", "Smith", "Patel", "Johnson", "Lopez", "Chen", "Williams", "Brown", "Martinez", "Tran",
        "Davis", "Lee", "Hernandez", "Wilson", "Reyes", "Kim", "Moore", "Santos", "Clark", "Lewis", "Young"]
CLIENT_LAST = ["Anderson", "Thompson", "White", "Harris", "Martin", "Jackson", "Lee", "Walker", "Hall", "Allen",
               "King", "Wright", "Scott", "Green", "Baker", "Adams", "Nelson", "Hill", "Campbell", "Mitchell",
               "Roberts", "Carter", "Phillips", "Evans", "Turner", "Parker", "Collins", "Edwards"]


def _loc(rng: random.Random, spread: float) -> dict:
    return {"lat": round(CENTER[0] + rng.uniform(-spread, spread), 4),
            "lon": round(CENTER[1] + rng.uniform(-spread, spread), 4)}


def build_world(seed: int = 7, n_caregivers: int = 40, n_clients: int = 26) -> dict:
    rng = random.Random(seed)
    caregivers = []
    used = set()
    for i in range(n_caregivers):
        gender = "F" if rng.random() < 0.7 else "M"
        while True:
            name = f"{rng.choice(FIRST_F if gender == 'F' else FIRST_M)} {rng.choice(LAST)}"
            if name not in used:
                used.add(name)
                break
        langs = ["English"] + ([rng.choice(EXTRA_LANGS)] if rng.random() < 0.45 else [])
        caregivers.append({
            "id": f"CG{i + 1:02d}", "name": name, "gender": gender,
            "skills": sorted(rng.sample(SKILLS, rng.randint(1, 3))),
            "languages": langs,
            "pet_allergy": rng.random() < 0.15,
            "max_weekly_hours": rng.choice([24, 28, 32, 40, 44, 48]),
            "reliability": round(rng.uniform(0.82, 0.99), 2),
            **_loc(rng, 0.28),
        })
    clients = []
    for i in range(n_clients):
        g = rng.random()
        clients.append({
            "id": f"CL{i + 1:02d}",
            "name": f"{rng.choice(['Mr.', 'Mrs.', 'Ms.'])} {CLIENT_LAST[i]}",
            "needs": sorted(rng.sample(SKILLS, rng.choice([0, 1, 1, 2]))),
            "gender_required": "F" if g < 0.15 else ("M" if g < 0.2 else None),
            "has_pets": rng.random() < 0.3,
            "blocked": [], "past_caregivers": [],
            **_loc(rng, 0.2),
        })
    world = {"week_start": WEEK_START.isoformat(), "caregivers": caregivers, "clients": clients, "shifts": []}
    index(world)
    # Blocked caregivers and visit history.
    for cl in clients:
        cl["blocked"] = [c["id"] for c in rng.sample(caregivers, rng.choice([0, 0, 1, 2]))]
    # Schedule: each client gets 3-6 shifts; assign a random caregiver who passes the hard rules.
    n = 0
    for cl in clients:
        slots = rng.sample([(d, b) for d in range(7) for b in BLOCKS], rng.randint(3, 6))
        for d, (st, en) in sorted(slots):
            n += 1
            shift = {"id": f"SH{n:03d}", "client_id": cl["id"], "caregiver_id": None,
                     "date": (WEEK_START + timedelta(days=d)).isoformat(), "start": st, "end": en}
            ok = [c for c in caregivers if not rules.check(world, shift, c)]
            if not ok:
                continue
            # Prefer caregivers the client already knows, so continuity exists.
            known = [c for c in ok if c["id"] in cl["past_caregivers"]]
            pick = rng.choice(known) if known and rng.random() < 0.6 else rng.choice(ok)
            shift["caregiver_id"] = pick["id"]
            world["shifts"].append(shift)
            if pick["id"] not in cl["past_caregivers"]:
                cl["past_caregivers"].append(pick["id"])
    # Extra past history (from earlier weeks).
    for cl in clients:
        for c in rng.sample(caregivers, 3):
            if c["id"] not in cl["past_caregivers"] and c["id"] not in cl["blocked"]:
                cl["past_caregivers"].append(c["id"])
    index(world)
    return world


def index(world: dict) -> dict:
    world["clients_by_id"] = {c["id"]: c for c in world["clients"]}
    world["caregivers_by_id"] = {c["id"]: c for c in world["caregivers"]}
    return world


def strip(world: dict) -> dict:
    return {k: v for k, v in world.items() if not k.endswith("_by_id")}


def load_world(path: str | Path = "data/world.json") -> dict:
    return index(json.loads(Path(path).read_text()))


# ---------------------------------------------------------------- cases

def _part_of_day(start: str) -> str:
    return {"08:00": "morning", "13:00": "afternoon", "18:00": "evening"}[start]


def _cancel_message(rng, world, shift, sent: datetime) -> str:
    cg_shifts_that_day = [s for s in world["shifts"]
                          if s["caregiver_id"] == shift["caregiver_id"] and s["date"] == shift["date"]]
    d = date.fromisoformat(shift["date"])
    days_ahead = (d - sent.date()).days
    when = "tomorrow" if days_ahead == 1 else rng.choice([f"on {d:%A}", f"this {d:%A}", f"{d:%A}"])
    client = world["clients_by_id"][shift["client_id"]]
    pod = _part_of_day(shift["start"])
    detail_opts = [f"{when} {pod}", f"my {pod} shift {when}", f"{client['name']} {when}",
                   f"the {int(shift['start'][:2]) % 12 or 12}{'am' if shift['start'] < '12' else 'pm'} visit {when}"]
    if len(cg_shifts_that_day) == 1:
        detail_opts.append(f"my shift {when}")
    detail = rng.choice(detail_opts)
    reason = rng.choice(["I'm running a fever", "my son is sick", "my car broke down", "I have a family emergency",
                         "I threw my back out", "I got called for jury duty", "my babysitter cancelled"])
    template = rng.choice([
        "Hi, {reason} and can't make {detail}. So sorry!!",
        "hey {reason}, wont be able to do {detail}",
        ("Good morning" if sent.hour < 12 else "Hi") + ". Unfortunately {reason}. I need to cancel {detail}.",
        "sorry to do this but {reason} - can someone cover {detail}?",
    ])
    return template.format(reason=reason, detail=detail)


def _note(rng, world, client, candidates) -> tuple[str, dict]:
    """Pick a free-text note whose meaning changes the right answer (or no note)."""
    by_struct = sorted(candidates, key=rules.structured_score, reverse=True)
    top = by_struct[0]
    cg_name = lambda cid: world["caregivers_by_id"][cid]["name"]
    firsts = [c["name"].split()[0] for c in world["caregivers"]]
    # Use the first name only when no other caregiver shares it, so the note is never ambiguous.
    first = lambda cid: cg_name(cid).split()[0] if firsts.count(cg_name(cid).split()[0]) == 1 else cg_name(cid)
    options = ["none"]
    if len(candidates) >= 2:
        options += ["favorite", "avoid"]
    langs = {l for c in candidates for l in c["languages"] if l != "English"}
    if langs:
        options.append("language")
    if top["overtime"] and any(not c["overtime"] for c in candidates):
        options.append("budget")
    kind = rng.choice(options)
    if kind == "favorite":
        cid = rng.choice([c["id"] for c in by_struct[1:]])
        txt = rng.choice([f"Client's daughter called last week, said her mom really loves {first(cid)}.",
                          f"{client['name']} keeps asking when {cg_name(cid)} is coming back.",
                          f"Family requested {first(cid)} whenever possible."])
        return txt, {"favorite": cid}
    if kind == "avoid":
        cid = top["id"]
        txt = rng.choice([f"Family complained about {first(cid)} being late twice. Use someone else if we can.",
                          f"{client['name']} was uncomfortable with {cg_name(cid)} last visit - avoid if possible.",
                          f"Please don't send {first(cid)} unless there's nobody else."])
        return txt, {"avoid": cid}
    if kind == "language":
        lang = rng.choice(sorted(langs))
        txt = rng.choice([f"{client['name']} is more comfortable in {lang}, English is limited.",
                          f"Prefers a caregiver who speaks {lang}.",
                          f"Client mostly speaks {lang} at home."])
        return txt, {"language": lang}
    if kind == "budget":
        txt = rng.choice(["We're way over on overtime this week, finance is watching.",
                          "Budget is tight this week - avoid overtime wherever possible."])
        return txt, {"budget_tight": True}
    return "", {}


def make_cases(world: dict, n: int, seed: int, prefix: str, n_no_candidate: int = 0) -> list[dict]:
    rng = random.Random(seed)
    cases, used = [], set()
    shifts = [s for s in world["shifts"]]
    rng.shuffle(shifts)
    empty_wanted = n_no_candidate
    for shift in shifts:
        if len(cases) >= n:
            break
        if shift["id"] in used:
            continue
        candidates, _ = rules.filter_candidates(world, shift)
        if not candidates and empty_wanted <= 0:
            continue
        if candidates and len(candidates) < 2:
            continue
        if not candidates:
            empty_wanted -= 1
        used.add(shift["id"])
        d = date.fromisoformat(shift["date"])
        days_before = rng.choice([1, 1, 2]) if d > WEEK_START + timedelta(days=1) else 1
        sent = datetime.combine(d - timedelta(days=days_before), datetime.min.time()) + timedelta(
            hours=rng.randint(7, 21), minutes=rng.choice([0, 12, 25, 40, 55]))
        client = world["clients_by_id"][shift["client_id"]]
        note, effects = _note(rng, world, client, candidates) if candidates else ("", {})
        cases.append({
            "case_id": f"{prefix}{len(cases) + 1:03d}",
            "caregiver_id": shift["caregiver_id"],
            "sent_at": sent.isoformat(timespec="minutes"),
            "message": _cancel_message(rng, world, shift, sent),
            "notes": note,
            "gold": {"shift_id": shift["id"], "acceptable": rules.acceptable(candidates, effects),
                     "escalate": not candidates, "note_effects": effects},
        })
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train", type=int, default=0, help="also write N training cases (different seed)")
    args = ap.parse_args()
    out = Path("data")
    out.mkdir(exist_ok=True)
    world = build_world(args.seed)
    (out / "world.json").write_text(json.dumps(strip(world), indent=1))
    all_cases = make_cases(world, 64, seed=args.seed + 1, prefix="C", n_no_candidate=4)
    random.Random(args.seed).shuffle(all_cases)
    for i, c in enumerate(all_cases):
        c["case_id"] = f"C{i + 1:03d}"
    dev, test = all_cases[:16], all_cases[16:]
    (out / "cases_dev.json").write_text(json.dumps(dev, indent=1))
    (out / "cases_test.json").write_text(json.dumps(test, indent=1))
    print(f"world: {len(world['caregivers'])} caregivers, {len(world['clients'])} clients, "
          f"{len(world['shifts'])} shifts | dev {len(dev)} | test {len(test)}")
    if args.train:
        # Training cases come from a different agency week, so the test set stays unseen.
        # Each world gives ~60 cases, so several separate weeks are generated.
        tr, k = [], 0
        tdir = out / "train"
        tdir.mkdir(exist_ok=True)
        while len(tr) < args.train:
            k += 1
            tw = build_world(args.seed + 1000 * k)
            wname = f"train_world_{k}.json"
            (tdir / wname).write_text(json.dumps(strip(tw), indent=1))
            for c in make_cases(tw, min(60, args.train - len(tr)), seed=args.seed + 2000 * k, prefix=f"T{k}_",
                                n_no_candidate=2):
                c["world"] = f"data/train/{wname}"
                tr.append(c)
        (tdir / "cases_train.json").write_text(json.dumps(tr, indent=1))
        print(f"train: {len(tr)} cases from {k} separate agency weeks")


if __name__ == "__main__":
    main()
