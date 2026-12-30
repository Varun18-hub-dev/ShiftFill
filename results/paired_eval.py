"""Replay matched simulated test outcomes with Python 3.9+ and no model calls."""
import json
from math import ceil
from pathlib import Path
from statistics import median


def read(run):
    path = Path(__file__).parent / f"agent_{run}__test" / "cases.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    cases = {r["case_id"]: r for r in rows}
    if len(cases) != len(rows) or not cases:
        raise ValueError(f"Empty or duplicate case IDs in {path}")
    return cases


def compare(agent, rules):
    if agent.keys() != rules.keys():
        raise ValueError("Unmatched test cases")
    for key in agent:
        for field in ("fillable", "ambiguous"):
            if agent[key][field] != rules[key][field]:
                raise ValueError(f"Inconsistent {field} for {key}")
    delta = [int(agent[k]["outcome_ok"]) - int(rules[k]["outcome_ok"]) for k in agent]
    print(f"Matched cases {len(delta)}, agent wins {delta.count(1)}, "
          f"losses {delta.count(-1)}, ties {delta.count(0)}")
    for name, data in (("Agent", agent), ("Rules", rules)):
        rows = list(data.values())
        times = sorted(r["seconds"] for r in rows)
        print(name, "correct", sum(r["outcome_ok"] for r in rows),
              "wrong assignments", sum(r["wrong_assignment"] for r in rows),
              "median seconds", median(times), "p95 seconds", times[ceil(.95*len(times))-1])
        eligible = [r for r in rows if r["fillable"] and not r["ambiguous"]]
        print("Unambiguous eligible shifts filled",
              sum(r["status"] == "filled" for r in eligible), "/", len(eligible))
        for label, subset in (("eligible", eligible),
                              ("ambiguous", [r for r in rows if r["ambiguous"]]),
                              ("unfillable, clear", [r for r in rows
                                                     if not r["fillable"] and not r["ambiguous"]])):
            print(label, "correct", sum(r["outcome_ok"] for r in subset), "/", len(subset))


if __name__ == "__main__":
    compare(read("deepseek_deepseek-flash"), read("rules"))
