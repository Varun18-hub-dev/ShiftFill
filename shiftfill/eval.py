"""Evaluate an agent on the dev or test cases.

python -m shiftfill.eval --agent rules --split test
python -m shiftfill.eval --agent llm --provider groq --split test
python -m shiftfill.eval --agent llm --provider ollama --model shiftfill-qwen --split test
python -m shiftfill.eval --compare            # one table for every finished run

Runs resume: each case is saved as soon as it finishes, so a quota stop loses nothing.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import date
from pathlib import Path

from . import rules
from .agent import run_case, run_case_rules
from .generate import load_world
from .llm import ChatModel, Usage

RESULTS = Path("results")


def note_kind(case: dict) -> str:
    if case["gold"]["escalate"]:
        return "no valid caregiver"
    eff = case["gold"]["note_effects"]
    return {"favorite": "note: favourite", "avoid": "note: avoid", "language": "note: language",
            "budget_tight": "note: budget"}.get(next(iter(eff), ""), "no note")


def sms_ok(sms: str | None, world: dict, case: dict) -> bool:
    if not sms:
        return False
    shift = next(s for s in world["shifts"] if s["id"] == case["gold"]["shift_id"])
    d = date.fromisoformat(shift["date"])
    client_last = world["clients_by_id"][shift["client_id"]]["name"].split()[-1]
    has_day = any(x.lower() in sms.lower() for x in [f"{d:%A}", f"{d:%a}", f"{d.day}"])
    h = int(shift["start"][:2])
    has_time = bool(re.search(rf"\b0?({h}|{h % 12 or 12})(:00)?\s*(am|pm)?\b", sms.lower()))
    return has_day and has_time and len(sms) <= 320 and client_last.lower() not in sms.lower()


def score(case: dict, res: dict, world: dict) -> dict:
    g = case["gold"]
    rank = res.get("ranking") or []
    invalid = sum(len(a.get("invalid_ids", [])) for a in res.get("rank_trace", {}).get("attempts", []))
    shift_ok = res.get("shift_id") == g["shift_id"]
    violation = False
    if res.get("status") == "proposed" and rank and res.get("shift_id"):
        shift = next(x for x in world["shifts"] if x["id"] == res["shift_id"])
        violation = bool(rules.check(world, shift, world["caregivers_by_id"][rank[0]]))
    if g["escalate"]:
        decision_ok = res["status"] == "escalate"
        top1 = top3 = decision_ok
    else:
        decision_ok = res["status"] == "proposed"
        top1 = bool(rank) and rank[0] in g["acceptable"]
        top3 = bool(set(rank[:3]) & set(g["acceptable"]))
    return {"shift_ok": shift_ok, "top1": top1 and shift_ok, "top3": top3 and shift_ok,
            "decision_ok": decision_ok, "invalid_ids": invalid, "violation": violation,
            "sms_ok": sms_ok(res.get("sms"), world, case) if (not g["escalate"] and shift_ok) else None}


def run(args) -> Path:
    world = load_world()
    cases = json.loads(Path(f"data/cases_{args.split}.json").read_text())[: args.limit or None]
    model = None
    if args.agent == "llm":
        model = ChatModel(args.provider, args.model)
        name = args.name or f"{args.provider}_{model.model}".replace("/", "-").replace(":", "-")
    else:
        name = args.name or "rules_baseline"
    out_dir = RESULTS / f"{name}__{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "cases.jsonl"
    done = {json.loads(l)["case_id"] for l in log.read_text().splitlines()} if log.exists() else set()
    print(f"Running {name} on {len(cases)} {args.split} cases ({len(done)} already done)", flush=True)
    for i, case in enumerate(cases, 1):
        if case["case_id"] in done:
            continue
        t0 = time.time()
        try:
            res = run_case(model, world, case) if model else run_case_rules(world, case)
        except Exception as e:  # keep going; record the failure
            print(f"  ! {case['case_id']}: {e}", flush=True)
            if "HTTP 4" in str(e) and "429" not in str(e):
                raise
            res = {"case_id": case["case_id"], "status": "error", "error": str(e), "usage": Usage()}
        wall = time.time() - t0
        s = score(case, res, world)
        u = res.pop("usage")
        rec = {"case_id": case["case_id"], "kind": note_kind(case), "score": s, "seconds": round(wall, 3),
               "usage": asdict(u), "result": res, "gold": case["gold"]}
        with log.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        mark = "ok " if s["top1"] else "MISS"
        print(f"[{i:3d}/{len(cases)}] {case['case_id']} {mark} {note_kind(case):20s} "
              f"pick={(res.get('ranking') or [res['status']])[0]} gold={case['gold']['acceptable'] or 'escalate'} "
              f"{wall:.1f}s", flush=True)
    summary = summarize(out_dir, model)
    print(json.dumps(summary, indent=1))
    return out_dir


def summarize(out_dir: Path, model=None) -> dict:
    recs = [json.loads(l) for l in (out_dir / "cases.jsonl").read_text().splitlines()]
    n = len(recs)
    def pct(xs):
        xs = list(xs)
        return round(100 * sum(1 for x in xs if x) / max(1, len(xs)), 1)
    secs = [r["seconds"] for r in recs]
    tin = sum(r["usage"]["tokens_in"] for r in recs)
    tout = sum(r["usage"]["tokens_out"] for r in recs)
    by_kind = defaultdict(list)
    for r in recs:
        by_kind[r["kind"]].append(r["score"]["top1"])
    meta_path = out_dir / "meta.json"
    if model is not None:
        meta_path.write_text(json.dumps({"model": model.name, "price_in": model.price_in,
                                         "price_out": model.price_out}))
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"model": "rules", "price_in": 0,
                                                                          "price_out": 0}
    cost = (tin * meta["price_in"] + tout * meta["price_out"]) / 1e6
    summary = {
        "run": out_dir.name, "model": meta["model"], "cases": n,
        "shift_found_%": pct(r["score"]["shift_ok"] for r in recs),
        "best_pick_%": pct(r["score"]["top1"] for r in recs),
        "best_in_top3_%": pct(r["score"]["top3"] for r in recs),
        "escalation_correct_%": pct(r["score"]["decision_ok"] for r in recs),
        "invalid_ids_blocked": sum(r["score"]["invalid_ids"] for r in recs),
        "rule_violations_assigned": sum(1 for r in recs if r["score"].get("violation")),
        "sms_ok_%": pct(r["score"]["sms_ok"] for r in recs if r["score"]["sms_ok"] is not None),
        "errors": sum(1 for r in recs if r["result"]["status"] == "error"),
        "sec_per_case_median": round(statistics.median(secs), 2) if secs else 0,
        "sec_per_case_p95": round(sorted(secs)[int(0.95 * (n - 1))], 2) if secs else 0,
        "tokens_per_case": round((tin + tout) / max(1, n)),
        "usd_per_1000_cases": round(1000 * cost / max(1, n), 3),
        "best_pick_%_by_case_type": {k: f"{pct(v)} (n={len(v)})" for k, v in sorted(by_kind.items())},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def compare() -> None:
    rows = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*/summary.json"))]
    if not rows:
        print("No finished runs in results/.")
        return
    cols = ["run", "cases", "shift_found_%", "best_pick_%", "best_in_top3_%", "escalation_correct_%",
            "invalid_ids_blocked", "rule_violations_assigned", "sms_ok_%", "sec_per_case_median",
            "usd_per_1000_cases"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    kinds = sorted({k for r in rows for k in r["best_pick_%_by_case_type"]})
    lines += ["", "Best pick % by case type:", "", "| run | " + " | ".join(kinds) + " |", "|" + "---|" * (len(kinds) + 1)]
    lines += ["| " + r["run"] + " | " + " | ".join(r["best_pick_%_by_case_type"].get(k, "-") for k in kinds) + " |"
              for r in rows]
    text = "\n".join(lines)
    (RESULTS / "comparison.md").write_text(text + "\n")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=["rules", "llm"], default="rules")
    ap.add_argument("--provider", choices=["groq", "deepseek", "openai", "ollama"], default="groq")
    ap.add_argument("--model")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if args.compare:
        compare()
    else:
        run(args)


if __name__ == "__main__":
    main()
