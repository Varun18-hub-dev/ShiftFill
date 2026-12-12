"""Evaluate the full agent loop: cancellation in -> shift filled or escalated.

Each case runs in a fresh in-memory database with simulated caregivers (fixed seed), in fully
automatic mode, until the shift's start time.

python -m shiftfill.eval_agent --engine rules --split test
python -m shiftfill.eval_agent --engine llm --provider groq --split dev
python -m shiftfill.eval_agent --compare
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from . import rules
from .llm import ChatModel, QuotaExhausted
from .service import Service
from .simulator import CaregiverSimulator, plan_reply
from .store import Store

RESULTS = Path("results")


def ground_truth(case: dict, seed: str = "eval") -> dict:
    """What a perfect agent could have achieved, from the simulator's (hidden) behaviour.

    fillable:  some allowed caregiver would accept the whole shift (directly, or after a question)
    ambiguous: the cancellation text matches more than one of the caregiver's shifts
    """
    st = Store()
    st.reset(clock=case["sent_at"])
    view = st.world()
    shift = next(x for x in view["shifts"] if x["id"] == case["gold"]["shift_id"])
    allowed = [c["id"] for c in rules.filter_candidates(view, shift)[0] if c["id"] != case["caregiver_id"]]
    sent = datetime.fromisoformat(case["sent_at"])
    open_view = st.world()
    for x in open_view["shifts"]:
        if x["id"] == shift["id"]:
            x["caregiver_id"] = None
    yes = [cg for cg in allowed if (lambda p: p["intent"] == "accept" or
                                    (p["intent"] == "question" and p["after_question"] == "accept"))(
        plan_reply(open_view, shift, cg, sent, seed))]
    return {"fillable": bool(yes), "would_accept": yes, "ambiguous": len(matching_shifts(view, case)) > 1}


def matching_shifts(view: dict, case: dict) -> list[str]:
    """Shifts the text could refer to: day word, part of day / time, client name (like a careful human)."""
    import re
    from .agent import DAYS, PARTS, upcoming_shifts
    sent = datetime.fromisoformat(case["sent_at"])
    opts = upcoming_shifts(view, case["caregiver_id"], sent)
    msg = case["message"].lower()
    if "tomorrow" in msg:
        opts = [o for o in opts if (datetime.fromisoformat(o["date"]).date() - sent.date()).days == 1]
    else:
        for i, name in enumerate(DAYS):
            if name in msg:
                opts = [o for o in opts if datetime.fromisoformat(o["date"]).weekday() == i]
    for part, start in PARTS.items():
        if part in msg:
            opts = [o for o in opts if o["start"] == start]
    m = re.search(r"\b(\d{1,2})(am|pm)\b", msg)
    if m:
        h = int(m.group(1)) % 12 + (12 if m.group(2) == "pm" else 0)
        opts = [o for o in opts if int(o["start"][:2]) == h]
    named = [o for o in opts if view["clients_by_id"][o["client_id"]]["name"].split()[-1].lower() in msg]
    return [o["id"] for o in (named or opts)]


def fair_ok(r: dict, gt: dict) -> bool:
    """Correct = filled the right shift when someone would accept; handed to a human when nobody would,
    or when the text was ambiguous (asking or escalating is right; guessing is not)."""
    if gt["ambiguous"]:
        return r["status"] == "needs_human" or (r["shift_correct"] and r["status"] == "filled")
    if gt["fillable"]:
        return r["status"] == "filled" and r["shift_correct"]
    return r["status"] == "needs_human"


def run_one(case: dict, engine: str, model_factory=None, seed: str = "eval") -> dict:
    st = Store()
    st.reset(clock=case["sent_at"])
    st.set_meta("mode", "auto")
    st.set_meta("engine", engine)
    gold_shift = st.shift(case["gold"]["shift_id"])
    st.set_notes(gold_shift["client_id"], case["notes"])
    sim = CaregiverSimulator(seed)
    svc = Service(st, model_factory=model_factory, simulator=sim)
    t0 = time.time()
    job_id = svc.inbound_sms(case["caregiver_id"], case["message"])
    svc.tick(until=datetime.fromisoformat(f"{gold_shift['date']}T{gold_shift['start']}"))
    wall = time.time() - t0
    job = st.job(job_id)
    offers = st.offers(job_id)
    assigned = job["outcome"].split()[-1] if job["status"] == "filled" else None
    filled_at = next((e["ts"] for e in st.events(job_id) if e["kind"] == "filled"), None)
    # Did the agent read replies right? Compare record_reply decisions with the simulator's truth.
    reads = []
    for e in st.events(job_id):
        if e["kind"] == "record_reply" and isinstance(e["detail"], dict) and "recorded" in str(e["detail"].get("result")):
            cg, dec = e["detail"]["args"]["caregiver_id"], e["detail"]["args"]["decision"]
            truth = sim.truth.get((job_id, cg), "unknown")
            want = {"accept": "accept", "decline": "decline", "partial": "decline", "unknown": "unclear"}.get(truth)
            reads.append(dec == want or (truth == "unknown" and dec == "unclear"))
    violation = False
    if assigned:
        view = st.world()
        target = next(x for x in view["shifts"] if x["id"] == job["shift_id"])
        target["caregiver_id"] = case["caregiver_id"]  # as it was before: the canceller held it
        violation = bool(rules.check(view, target, st.ref["caregivers_by_id"][assigned]))
    g = case["gold"]
    gt = ground_truth(case, seed)
    return {
        "fillable": gt["fillable"], "ambiguous": gt["ambiguous"],
        "case_id": case["case_id"],
        "shift_correct": job["shift_id"] == g["shift_id"],
        "wrong_shift_opened": bool(job["shift_id"]) and job["shift_id"] != g["shift_id"],
        "status": job["status"],
        "assigned": assigned,
        "outcome_ok": None,  # filled in below by fair_ok
        "first_offer_best": bool(offers) and offers[0]["caregiver_id"] in g["acceptable"],
        "wrong_assignment": bool(assigned) and sim.truth.get((job_id, assigned)) != "accept",
        "rule_violation": violation,
        "reply_reads": reads,
        "offers": len(offers),
        "minutes_to_fill": (datetime.fromisoformat(filled_at) - datetime.fromisoformat(case["sent_at"])
                            ).total_seconds() / 60 if filled_at else None,
        "model_calls": svc.usage.calls, "tokens_in": svc.usage.tokens_in, "tokens_out": svc.usage.tokens_out,
        "seconds": round(wall, 2), "escalate_reason": job["outcome"] if job["status"] == "needs_human" else None,
        "timeline": [(e["ts"][11:], e["actor"], e["kind"]) for e in st.events(job_id)],
    } | {}


def _finish(r: dict, case: dict) -> dict:
    gt = ground_truth(case)
    r["fillable"], r["ambiguous"] = gt["fillable"], gt["ambiguous"]
    r["outcome_ok"] = fair_ok(r, gt)
    r["missed_fill"] = gt["fillable"] and r["status"] != "filled" and not gt["ambiguous"]
    return r


def run(args) -> None:
    cases = json.loads(Path(f"data/cases_{args.split}.json").read_text())[: args.limit or None]
    factory, price = None, (0.0, 0.0)
    name = args.name or "agent_rules"
    if args.engine == "llm":
        probe = ChatModel(args.provider, args.model)
        factory = lambda: probe  # one client, usage accumulates per Service
        price = (probe.price_in, probe.price_out)
        name = args.name or f"agent_{args.provider}_{probe.model}".replace("/", "-").replace(":", "-")
    out = RESULTS / f"{name}__{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps({"engine": args.engine, "price_in": price[0], "price_out": price[1]}))
    log = out / "cases.jsonl"
    if log.exists():  # drop cases that only failed because of rate limits, so they run again
        keep = [l for l in log.read_text().splitlines()
                if not any(x in (json.loads(l).get("escalate_reason") or "") for x in ("HTTP 4", "HTTP 5"))]
        log.write_text("".join(k + "\n" for k in keep))
    done = {json.loads(l)["case_id"] for l in log.read_text().splitlines()} if log.exists() else set()
    print(f"Agent eval: {name} on {len(cases)} {args.split} cases ({len(done)} already done)", flush=True)
    for i, c in enumerate(cases, 1):
        if c["case_id"] in done:
            continue
        try:
            r = _finish(run_one(c, args.engine, factory), c)
        except QuotaExhausted as e:
            print(f"\nStopped: {e}\nNo case was counted as failed. Finished cases are saved. Run the same command later and it continues from "
                  f"{c['case_id']}.", flush=True)
            break
        with log.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"[{i:3d}/{len(cases)}] {c['case_id']} {'ok ' if r['outcome_ok'] else 'BAD'} {r['status']:11s} "
              f"assigned={r['assigned']} offers={r['offers']} calls={r['model_calls']} {r['seconds']}s"
              + (f"  ({r['escalate_reason']})" if r["escalate_reason"] else ""), flush=True)
    if log.exists() and log.read_text().strip():
        print(json.dumps(summarize(out), indent=1))


def summarize(out: Path) -> dict:
    recs = [json.loads(l) for l in (out / "cases.jsonl").read_text().splitlines()]
    meta = json.loads((out / "meta.json").read_text())
    n = len(recs)

    def pct(xs):
        xs = list(xs)
        return round(100 * sum(1 for x in xs if x) / max(1, len(xs)), 1)

    reads = [x for r in recs for x in r["reply_reads"]]
    mins = [r["minutes_to_fill"] for r in recs if r["minutes_to_fill"] is not None]
    tin, tout = sum(r["tokens_in"] for r in recs), sum(r["tokens_out"] for r in recs)
    s = {
        "run": out.name, "cases": n,
        "correct_outcome_%": pct(r["outcome_ok"] for r in recs),
        "fill_rate_when_fillable_%": pct(r["status"] == "filled" for r in recs if r.get("fillable") and not r.get("ambiguous")),
        "missed_fills": sum(1 for r in recs if r.get("missed_fill")),
        "fillable_cases": sum(1 for r in recs if r.get("fillable") and not r.get("ambiguous")),
        "filled_%": pct(r["status"] == "filled" for r in recs),
        "shift_identified_%": pct(r["shift_correct"] for r in recs),
        "wrong_shift_opened": sum(r["wrong_shift_opened"] for r in recs),
        "first_offer_to_best_%": pct(r["first_offer_best"] for r in recs),
        "reply_read_accuracy_%": pct(reads),
        "wrong_assignments": sum(r["wrong_assignment"] for r in recs),
        "rule_violations": sum(r["rule_violation"] for r in recs),
        "offers_per_case": round(sum(r["offers"] for r in recs) / max(1, n), 2),
        "median_minutes_to_fill": round(statistics.median(mins), 1) if mins else None,
        "model_calls_per_case": round(sum(r["model_calls"] for r in recs) / max(1, n), 1),
        "usd_per_1000_cases": round(1000 * (tin * meta["price_in"] + tout * meta["price_out"]) / 1e6 / max(1, n), 3),
        "sec_per_case_median": round(statistics.median([r["seconds"] for r in recs]), 2),
    }
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def rescore() -> None:
    """Re-apply the fair scoring to saved runs (no model calls)."""
    for log in sorted(RESULTS.glob("agent_*/cases.jsonl")):
        split = "dev" if log.parent.name.endswith("__dev") else "test"
        cases = {c["case_id"]: c for c in json.loads(Path(f"data/cases_{split}.json").read_text())}
        recs = [_finish(json.loads(l), cases[json.loads(l)["case_id"]]) for l in log.read_text().splitlines()]
        log.write_text("".join(json.dumps(r) + "\n" for r in recs))
        summarize(log.parent)
        print("rescored", log.parent.name)
    compare()


def compare() -> None:
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("agent_*/summary.json"))]
    if not rows:
        print("No agent runs yet.")
        return
    cols = list(rows[0].keys())
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r.get(c)) for c in cols) + " |" for r in rows]
    text = "\n".join(lines)
    (RESULTS / "agent_comparison.md").write_text(text + "\n")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["rules", "llm"], default="rules")
    ap.add_argument("--provider", choices=["groq", "deepseek", "openai", "ollama"], default="groq")
    ap.add_argument("--model")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--rescore", action="store_true", help="re-apply fair scoring to saved runs")
    a = ap.parse_args()
    rescore() if a.rescore else compare() if a.compare else run(a)


if __name__ == "__main__":
    main()
