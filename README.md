# ShiftFill: an AI agent that fills open shifts for home-care agencies

When a caregiver texts *"my son is sick, can't make tomorrow morning"*, someone at a home-care agency
has to work out which visit that is, find who can legally and practically cover it, text people one by
one, read their replies, and confirm someone before an elderly client is left without care.

ShiftFill is an agent that does that job. It gets a goal ("get this shift covered before it starts"),
decides its own next step with tools, waits for replies, reads them, tries the next person, and hands the
case to a human when it should. Guardrails in the tools keep it inside the agency's rules.

All data is synthetic: a fake Dallas agency week with 40 caregivers, 26 clients and 128 shifts.

![Caregiver app with the map of visits that need someone](docs/caregiver.png)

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

## Live pilot (real people, real time)

**https://shiftfill-y885.onrender.com** now runs a live pilot with friends in Bengaluru:

1. Anyone can join as a **family** or a **caregiver** with just a name and their location (phone GPS,
   adjustable pin). No accounts or passwords; a consent note explains what is recorded.
2. A family asks for a care visit: when, how long, what help is needed, and a note.
3. Every caregiver who is **online** within 25 km sees it on their map at once, and the **AI agent** also
   offers it to the best-matched caregivers. The first to accept gets it; the family sees who's coming.
4. A caregiver can decline ("Not for me", and the agent moves on) or cancel later ("I can't make it", and the
   visit reopens and the agent looks again).

The same hard rules apply as in the simulated evaluation: a caregiver who lacks a skill the visit needs is
refused, even if they try from the map. Locations are stored rounded to about 100 m and shown to others a
few hundred metres off until a visit is confirmed. Anyone can delete their data from the app.

`/pilot` shows live totals (people, requests, fills, median time to accept, accepted via AI offer vs map,
declines, cancellations, guardrail blocks); with the admin token it shows the full event log with names and
exports it as CSV.

<p><img src="docs/live_caregiver_phone.png" width="260" alt="Caregiver on a phone: the AI picked them for a request"> <img src="docs/live_family.png" width="520" alt="Family: Ravi Kumar is coming, 4.9 km away"></p>

### Pilot 1: 14 December 2026, evening (Bengaluru and Doddaballapur)

Friends in three places (central Bengaluru, another part of Bengaluru about 20 km away, and Doddaballapur
about 40 km north) used the app on their own phones. Numbers from the event log up to 22:18 (names removed):

| | |
|---|---|
| People who joined | 17 sign-ups (10 caregivers, 7 families), including a few test duplicates |
| Care requests | 7 |
| Accepted by a caregiver | 6 accepts across 5 visits; median **2 minutes** from request to accept |
| Accepts that came from the AI's direct offer | **0 of 6** (all came from the map) |
| AI offers sent | 10 |
| Caregivers who accepted and then cancelled | 3; each time the visit reopened and the agent re-offered it within seconds |
| Handed to a human by the agent | 4 (3 with no qualified caregiver online, 1 after 35 min without replies) |
| Agent actions blocked by the rules | 2: the AI put the family's name in an offer text; it rewrote both offers without it |

**What the pilot found, and what was changed** (each has a regression test built from the real case):

1. **Nobody accepted through the AI's offer.** The pick was a small label in a list, and people took visits
   straight from the map. Now an AI pick appears as a banner at the top with Accept / Not for me, plays a
   sound, vibrates, shows "(1)" in the tab title and, if allowed, sends a phone notification.
2. **A caregiver who cancelled was offered the same visit again** 5 minutes later ("he is far away"). The
   agent only excluded the most recent canceller. Now nobody who cancelled a visit is offered it again or can
   take it from the map.
3. **Two caregivers cancelled saying "far" while the app showed 0.2 and 2.6 km**, which suggests a misplaced
   location pin. Joining now requires confirming the pin, and warns when the phone's GPS is rough.
4. **Late visits were cut at midnight** (2 hours asked for 23:15 became 23:15-23:59). Visits can now run
   past midnight, and overnight visits count correctly for double-booking.

These fixes were made after the pilot, so their effect still needs a second pilot to measure.

Run it locally: `uvicorn shiftfill.liveweb:app`. The simulated demo agency is still available with
`uvicorn shiftfill.web:app` (it's what the evaluation below uses).

## The simulated demo agency

Run locally with `uvicorn shiftfill.web:app` (fake Dallas agency, demo clock runs at 10x).

Three apps share one agent and one set of rules:

| App | Who | What they can do |
|---|---|---|
| **Family** (`/family`) | Relatives arranging care | See upcoming visits and who's coming; watch a cancelled visit go from "Finding a caregiver" to "Covered by …"; ask for an extra visit; cancel a visit; tell the agency preferences (people they like or want to avoid, languages), which the agent uses when choosing |
| **Caregiver** (`/caregiver`) | Caregivers on their phones | Go online to see a map of visits that need someone near them (approximate area only, no client name until confirmed); take a visit from the map; accept, decline or reply to offers; cancel their own visit ("I can't make it") |
| **Agency** (`/coordinator`) | Coordinators | Watch the agent work, approve or reject assignments, see every job's full timeline, set autonomy and the demo clock |

Every action goes through the same hard rules: taking a visit from the map is refused if the caregiver is
double-booked, unqualified, too far, over their hours or blocked by the client. Caregivers who are online
are treated as real people, so the simulator never answers for them; offline caregivers can be simulated.
There's also a JSON API (`/docs`) for automated testers.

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

### Results, full agent loop (test set, 48 held-out cases)

Scoring uses the simulator's hidden truth: in 35 cases at least one allowed caregiver would have said yes
(**fillable**), in 12 nobody would, and 1 text was genuinely ambiguous. A correct outcome is a fill when
someone would accept, and a handover to a human otherwise.

| | LLM agent (DeepSeek V4.1 Flash) | Rules agent (keywords) |
|---|---|---|
| **Filled when fillable** | **35 / 35 (100%)** | 19 / 35 (54%) |
| Correct outcome, all 48 | **100%** | 64.6% |
| Replies read correctly | **92.6%** | 64.2% |
| First offer to the playbook's best caregiver | **87.5%** | 37.5% |
| Wrong assignments (assigned someone who didn't accept) | **0** | 2 |
| Wrong shift opened | **0** | 1 |
| Hard-rule violations | 0 | 0 |
| Partial offers correctly refused ("only if I can come an hour late") | yes, every time | no |
| Offers per case / median minutes to fill | 2.8 / 50 | 4.0 / 44 |
| Model calls per case | 13.3 | 0 |
| Cost per 1000 shifts (DeepSeek peak list price; real cost lower with caching) | ~$11 | $0 |

Dev set (16 cases): LLM agent 100% correct, 15/15 fillable filled; rules agent 75%.

**What went wrong, honestly:**
- One ambiguous text ("cancel Mrs. Martin tomorrow", with two visits with Mrs. Martin that day): the agent
  escalated instead of guessing, which is right, but asking the caregiver would be better. The rules agent
  guessed. (This text came from a bug in the case generator.)
- One case where nobody would accept: the agent kept waiting on a caregiver who never replied, for 9 hours,
  until the step limit handed it to a human. The outcome was right but slow. Fixed afterwards: offers with no
  reply expire after 60 minutes and the agent is told to move on. This fix was made after seeing the test
  set, so it needs checking on fresh cases before claiming a gain.
- An earlier dev run opened the wrong shift once ("tomorrow" vs tonight). Fixed by labelling shifts
  today/tomorrow and by naming the cancelled shift in the confirmation text, so the caregiver can reply WRONG.

The hosted model was also tried on Groq (GPT-OSS 120B), but the free tier's 200k tokens per day covers
only about 8 agent cases, so the full run used DeepSeek.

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
python -m pytest -q                         # 46 tests, no API key needed

uvicorn shiftfill.web:app --reload          # http://127.0.0.1:8000
```

For the LLM engine, copy `.env.example` to `.env` and add a DeepSeek or Groq key, and set `LLM_PROVIDER` for the web app.
`python -m shiftfill.llm deepseek` lists the models your key can use.

```bash
python -m shiftfill.eval_agent --engine rules --split test
python -m shiftfill.eval_agent --engine llm --provider deepseek --split dev   # 16 cases first
python -m shiftfill.eval_agent --engine llm --provider deepseek --split test
python -m shiftfill.eval_agent --rescore                     # fair scoring for saved runs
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
shiftfill/liveweb.py     live pilot app (real people); shiftfill/live.py builds the agent's world from them
shiftfill/web.py         simulated demo agency; templates/ and static/ for all pages
shiftfill/eval_agent.py  full-loop evaluation
shiftfill/rules.py       hard rules, playbook, answer key
shiftfill/llm.py         client for Groq / OpenAI / Ollama, with tool calling
shiftfill/agent.py, eval.py   single-decision pipeline and its evaluation
shiftfill/generate.py    synthetic agency and cases
tests/                   46 tests: guardrails, approvals, deadlines, restart, web API
```
