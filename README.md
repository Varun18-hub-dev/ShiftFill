# ShiftFill: an AI agent that fills open shifts for home-care agencies

When a caregiver texts *"my son is sick, can't make tomorrow morning"*, someone at a home-care agency
has to work out which visit that is, find who can legally and practically cover it, text people one by
one, read their replies, and confirm someone before an elderly client is left without care.

ShiftFill is an agent that does that job. It gets a goal ("get this shift covered before it starts"),
decides its own next step with tools, waits for replies, reads them, tries the next person, and hands the
case to a human when it should. Guardrails in the tools keep it inside the agency's rules.

All data is synthetic: a fake Dallas agency week with 40 caregivers, 26 clients and 128 shifts.

![Coordinator dashboard](docs/dashboard.png)

## What the agent does

```
caregiver texts ──▶ find_my_shifts ──▶ open_shift ──▶ list_candidates ──▶ send_offer ──▶ wait
                                                        (hard rules        │
                                                         applied in code)  ▼
                          ┌──── record_reply ◀── replies arrive ("no problem, I'll be there",
                          │                                      "yes but only till 11", "which client?")
                          ▼
         accepted ──▶ assign ──▶ coordinator approves ──▶ filled, others told "no longer needed"
         declined / silent ──▶ next candidate          question ──▶ send_message ──▶ wait
         nobody left / too close to start ──▶ escalate to a human
```

The model chooses which tool to call next. The tools enforce the rules:

| Guardrail | Where |
|---|---|
| Only caregivers who pass the hard rules (skills, double-booking, weekly hours, distance, client blocks, gender, pets) can be offered or assigned | `send_offer`, `assign` re-check live |
| Can't assign anyone who hasn't accepted; can't record a reply that doesn't exist | `assign`, `record_reply` |
| Can only open a shift that belongs to the caregiver who texted | `open_shift` |
| At most 2 offers waiting at once, 8 per shift; no offers within 30 min of the start | `send_offer` |
| Texts can't contain the client's name; 320 characters max | `send_offer`, `send_message` |
| Not filled 1 hour before the start, or 40 model steps used: a human takes over | service clock |
| Every tool call, refusal and decision goes into an audit log | `events` table |

**Autonomy levels** (set by the coordinator): approve every offer, auto-offer but approve the assignment
(default), or fully automatic.

**Two engines, same tools:** `llm` (the model decides each step) and `rules` (a fixed script with keyword
reply reading, used as the baseline and when no API key is set).

## The product

- **Coordinator dashboard** (`/`): jobs, approvals with approve/reject, live agent activity, demo clock,
  autonomy and engine settings.
- **Job page** (`/jobs/<id>`): the full audit timeline, offers and texts.
- **Caregiver phone** (`/phone`): act as any caregiver; cancel a shift or reply to offers like a real person.
- **API** (`/docs`): the same actions as JSON endpoints, for automated testers.
- State is stored in SQLite and survives restarts. Simulated caregivers can be switched off, so real
  people answer from the phone page instead.

![Job timeline](docs/job.png)

## Evaluation

48 held-out cancellation cases (16 more for development). Each runs in a fresh database, fully automatic,
with **simulated caregivers** who reply realistically: clear yes and no, messy yeses ("no problem, I'll be
there"), partial offers that are not a yes ("yes but only till 11"), questions first, or silence. The
simulator is seeded, so runs are repeatable, and it knows each caregiver's true intent, so we can check
whether the agent read replies correctly.

| Metric | Meaning |
|---|---|
| correct outcome | filled when someone could cover; escalated when nobody could |
| wrong shift opened | the agent opened a different visit than the one cancelled (harmful) |
| first offer to best | the first person offered is the playbook's best choice |
| reply read accuracy | replies recorded as accept / decline / unclear correctly |
| wrong assignments | assigned someone who did not actually accept (harmful) |
| rule violations | assigned someone who fails a hard rule (must be 0) |
| minutes to fill, offers, model calls, $ per 1000 | speed and cost |

### Results, full agent loop (test set, 48 cases)

| Engine | Correct outcome | Filled | Wrong shift opened | First offer to best | Reply reading | Wrong assignments | Rule violations | $ / 1000 |
|---|---|---|---|---|---|---|---|---|
| Rules (keywords) | 50.0% | 43.8% | 1 | 37.5% | 64.2% | 2 | 0 | 0 |
| LLM agent (Groq, GPT-OSS 120B) | *to run* | | | | | | | |

The keyword baseline reads "no problem, I'll be there" as a **no** and "sure, but I'd have to leave 2
hours early" as a **yes**. That causes missed fills and two wrong assignments. Reading messy replies and
weighing free-text notes is what the model is for. The hard rules hold for both engines.

### Earlier result: single ranking decision

Before the agent loop, one decision was tested in isolation: given the open shift and client notes, pick
the best replacement ([`results/comparison.md`](results/comparison.md)).

| | Best pick (dev, 16) | Best pick (test, 48) | "Avoid" notes (test) | Invalid IDs blocked | $ / 1000 |
|---|---|---|---|---|---|
| Rules, no notes | 37.5% | 43.8% | 0% (n=17) | 0 | 0 |
| GPT-OSS 120B (Groq) | 93.8% | **97.9%** | **100%** (n=17) | 3 | $0.53 |

The model followed free-text notes it was never trained on, and the guardrail caught 3 caregiver IDs it
proposed that were not allowed, so no forbidden caregiver was ever offered.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                         # 22 tests, no API key needed

uvicorn shiftfill.web:app --reload          # http://127.0.0.1:8000
```

For the LLM engine, copy `.env.example` to `.env` and add a free Groq key (https://console.groq.com/keys).
`python -m shiftfill.llm` lists the models your key can use.

```bash
python -m shiftfill.eval_agent --engine rules --split test
python -m shiftfill.eval_agent --engine llm --split dev      # 16 cases first
python -m shiftfill.eval_agent --engine llm --split test
python -m shiftfill.eval_agent --compare                     # writes results/agent_comparison.md
```

Runs save each case as it finishes and resume after a rate-limit stop. `docker build -t shiftfill .`
builds a container that serves the app on `$PORT`.

## Next

1. **User testing:** real people and browser-driving test agents use the phone page and dashboard.
2. **Small model:** fine-tune Qwen 2.5 on agent runs from separate fake agency weeks
   (`python -m shiftfill.generate --train 400`), serve it with Ollama, and compare it with the hosted
   model on the same eval: outcomes, harmful errors, speed and cost per 1000 shifts.

## Limitations

- Synthetic agency, cases and caregiver behaviour; real texts and real people are messier.
- The demo clock is simulated; no real SMS is sent (approved texts are only logged).
- Simulated replies that are queued in memory are lost if the server restarts.
- The playbook is simplified. Real agencies also deal with state overtime law, EVV and payroll.

## Layout

```
shiftfill/service.py     agent loop, tools and guardrails, rules engine, clock and deadlines
shiftfill/store.py       SQLite: shifts, jobs, offers, texts, approvals, audit log
shiftfill/simulator.py   simulated caregivers with true intents
shiftfill/web.py         FastAPI app and API; templates/ for the pages
shiftfill/eval_agent.py  full-loop evaluation
shiftfill/rules.py       hard rules, playbook, answer key
shiftfill/llm.py         client for Groq / OpenAI / Ollama, with tool calling
shiftfill/agent.py, eval.py   single-decision pipeline and its evaluation
shiftfill/generate.py    synthetic agency and cases
tests/                   22 tests: guardrails, approvals, deadlines, restart, web API
```
