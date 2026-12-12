# ShiftFill: an open-shift agent for home care

When a caregiver texts *"my son is sick, can't make tomorrow morning"*, someone at a home-care agency has to
work out which visit that is, find who can legally and practically cover it, pick the best person, and text
them, often late at night. ShiftFill does that, and a coordinator approves before anything is sent.

All data is synthetic: a fake Dallas agency week with 40 caregivers, 26 clients and 128 shifts.

```
caregiver's text ──(model)──▶ which shift?
                                  │
                                  ▼
                       hard rules in plain code           ← skills, double-booking, weekly hours,
                                  │                          distance, client blocks, gender, pets
                                  ▼
          allowed candidates + client notes ──(model)──▶ ranked top 3 + reason
                                  │                        (guardrail: only allowed IDs accepted)
                                  ▼
                        draft SMS ──▶ coordinator approves / rejects ──▶ outbox
```

## Design decisions

- **The model never checks the rules; code does.** A model can't propose a double-booked or unqualified
  caregiver, because it only sees caregivers who already passed the hard rules. If it invents an ID anyway,
  the ID is rejected, the model is told why, and after a second failure the case goes to a human.
- **The model is used only where text matters:** reading a messy cancellation text, applying free-text
  notes ("family complained about Joy being late twice"), and writing the SMS.
- **A human approves every message.** The agent proposes and a coordinator decides.
- **Escalate instead of guessing.** If the shift is unclear or nobody passes the rules, a person is asked.

## Evaluation

64 cases (16 dev, 48 held-out test). Each case has an answer key computed from the agency's written
[coordinator playbook](shiftfill/rules.py) (continuity, notes, language, overtime, distance, reliability).
The model gets the same playbook in its prompt. Most cases carry a note that changes the right answer,
which plain code can't read.

| Metric | What it measures |
|---|---|
| shift found | the text was matched to the right visit |
| best pick | the first choice is the playbook's best answer (ties allowed) |
| best in top 3 | the best answer is among the three suggestions |
| escalation correct | goes to a human when, and only when, nobody can cover |
| invalid IDs blocked | made-up or forbidden caregivers the guardrail caught |
| rule violations assigned | proposed caregivers who fail a hard rule (must be 0) |
| SMS ok | has the day and time, under 320 characters, no client name |
| sec / case, $ / 1000 cases | speed and cost |

### Results (held-out test set, 48 cases)

| Agent | Shift found | Best pick | Best in top 3 | Escalation | Rule violations | $ / 1000 cases |
|---|---|---|---|---|---|---|
| Rules only, no model | 97.9% | 43.8% | 93.8% | 100% | 0 | 0 |
| Hosted LLM (Groq, Llama 3.3 70B) | *to run* | | | | | |
| Fine-tuned small model (Qwen 2.5, local) | *planned* | | | | | |

The rules-only baseline gets every case without a note right and **0% of the "avoid this caregiver" cases**,
because that information exists only as text. That gap is what the model is for.
Full breakdown: [`results/comparison.md`](results/comparison.md).

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env              # add a free Groq key from https://console.groq.com/keys

python -m pytest -q               # guardrail and rule tests (no key needed)
python -m shiftfill.eval --agent rules --split test
python -m shiftfill.eval --agent llm --provider groq --split dev     # try 16 cases first
python -m shiftfill.eval --agent llm --provider groq --split test
python -m shiftfill.eval --compare                                    # writes results/comparison.md

streamlit run app.py              # coordinator console
```

Runs save each case as it finishes and resume after a rate-limit stop. `python -m shiftfill.generate`
rebuilds the data (fixed seed, so the files are the same each time).

## Next: can a small model replace the hosted one?

Calling a hosted LLM for every cancellation costs money and adds latency. The plan:

1. Generate training cases from **separate fake agency weeks** (`python -m shiftfill.generate --train 400`),
   so the test set stays unseen.
2. Fine-tune Qwen 2.5 (1.5B / 3B) with LoRA on Kaggle.
3. Serve it locally with Ollama and run the **same eval** (`--provider ollama --model <name>`), comparing
   accuracy, rule violations, speed and cost per 1000 cases.

Self-hosting isn't free (the server costs money), so the question is at what volume it becomes cheaper,
and whether accuracy holds.

## Limitations

- Synthetic data and a simplified playbook. Real agencies have more rules (state overtime law, EVV, payroll).
- The answer key comes from the playbook's point values, so "best" means "best by the written policy".
- Messages are template-generated; real texts are messier.
- SMS sending is simulated: approved texts are logged to `results/outbox.jsonl`.

## Layout

```
shiftfill/rules.py      hard rules, playbook, answer key
shiftfill/agent.py      pipeline, guardrails, rules-only baseline, approval outbox
shiftfill/llm.py        client for Groq / OpenAI / Ollama (OpenAI-compatible)
shiftfill/generate.py   synthetic agency, cancellations and notes
shiftfill/eval.py       metrics, resumable runs, comparison table
app.py                  Streamlit coordinator console
tests/                  rule, guardrail, escalation and client tests
```
