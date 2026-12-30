# Compare matched shift outcomes and tail latency

The agent corrected 17 rules failures across 48 held-out simulations. The gain came from 16 eligible shifts and one unfillable case. The agent took 31.42 seconds at p95 versus 0.02 for rules. These timings measure simulator execution. Live acceptance needs separate evaluation.

Run `python results/paired_eval.py` from the repository root with Python 3.9+ to replay committed data offline.

```text
Matched cases 48, agent wins 17, losses 0, ties 31
Agent correct 48 wrong assignments 0 median seconds 12.695 p95 seconds 31.42
Unambiguous eligible shifts filled 35 / 35
eligible correct 35 / 35
ambiguous correct 1 / 1
unfillable, clear correct 12 / 12
Rules correct 31 wrong assignments 2 median seconds 0.01 p95 seconds 0.02
Unambiguous eligible shifts filled 19 / 35
eligible correct 19 / 35
ambiguous correct 1 / 1
unfillable, clear correct 11 / 12
```
