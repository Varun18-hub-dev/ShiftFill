| run | cases | shift_found_% | best_pick_% | best_in_top3_% | escalation_correct_% | invalid_ids_blocked | rule_violations_assigned | sms_ok_% | sec_per_case_median | usd_per_1000_cases |
|---|---|---|---|---|---|---|---|---|---|---|
| groq_openai-gpt-oss-120b__dev | 16 | 93.8 | 93.8 | 93.8 | 100.0 | 0 | 0 | 100.0 | 10.75 | 0.558 |
| groq_openai-gpt-oss-120b__test | 48 | 100.0 | 97.9 | 100.0 | 100.0 | 3 | 0 | 100.0 | 10.23 | 0.53 |
| rules_baseline__dev | 16 | 100.0 | 37.5 | 75.0 | 100.0 | 0 | 0 | 100.0 | 0.0 | 0.0 |
| rules_baseline__test | 48 | 97.9 | 43.8 | 93.8 | 100.0 | 0 | 0 | 100.0 | 0.0 | 0.0 |

Best pick % by case type:

| run | no note | no valid caregiver | note: avoid | note: budget | note: favourite | note: language |
|---|---|---|---|---|---|---|
| groq_openai-gpt-oss-120b__dev | 100.0 (n=2) | 100.0 (n=1) | 100.0 (n=4) | 100.0 (n=1) | 100.0 (n=4) | 75.0 (n=4) |
| groq_openai-gpt-oss-120b__test | 91.7 (n=12) | 100.0 (n=3) | 100.0 (n=17) | - | 100.0 (n=10) | 100.0 (n=6) |
| rules_baseline__dev | 100.0 (n=2) | 100.0 (n=1) | 0.0 (n=4) | 0.0 (n=1) | 50.0 (n=4) | 25.0 (n=4) |
| rules_baseline__test | 100.0 (n=12) | 100.0 (n=3) | 0.0 (n=17) | - | 40.0 (n=10) | 33.3 (n=6) |
