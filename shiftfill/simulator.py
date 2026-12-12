"""Simulated caregivers, for the demo and the evaluation.

Each caregiver answers an offer the way a real one might: yes, no, a partial "only till 11", a
question first, or silence. The behaviour is deterministic for a given (seed, shift, caregiver), so
evaluation runs are repeatable. The TRUE intent is kept separately, so the evaluation can check
whether the agent read the reply correctly.
"""
from __future__ import annotations

import hashlib
import random
from datetime import datetime, timedelta

from . import rules

# Real texts are messy: "no problem" is a yes, "yes but only till 11" is not.
ACCEPT = ["Yes I can take it", "sure, I'll be there", "Yes! count me in", "ok I can do that one",
          "no problem, I'll be there", "sorry just saw this - yes I can do it", "absolutely 👍",
          "I can do it, no worries"]
DECLINE = ["sorry, can't that day", "No, I'm busy then", "can't make it sorry", "not this time",
           "I wish I could but I'm out of town", "ugh I'd love to but my daughter has a recital", "pass this time",
           "yes I saw it but I can't, sorry"]
PARTIAL = ["yes but only till 11", "sure, but I'd have to leave 2 hours early", "I can do the first half only",
           "ok if I can come an hour late?"]
QUESTION = ["which client is it?", "how far is it?", "is it the whole 4 hours?"]
AFTER_Q_ACCEPT = ["ok that works, yes I'll take it", "fine, I'll do it", "alright, I'm in", "no problem then, I'll go"]
AFTER_Q_DECLINE = ["hmm too far for me, sorry", "nah, that's too much for me", "I'll pass, thanks"]


def _rng(seed: str, *parts) -> random.Random:
    h = hashlib.sha256("|".join([seed, *map(str, parts)]).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


def plan_reply(world: dict, shift: dict, cg_id: str, sent_at: datetime, seed: str = "sim") -> dict:
    """Decide how this caregiver will respond to an offer for this shift.

    Returns {"intent": accept|decline|partial|question|silent, "delay_min": int,
             "text": str, "after_question": accept|decline}"""
    r = _rng(seed, shift["id"], cg_id)
    cg = world["caregivers_by_id"][cg_id]
    client = world["clients_by_id"][shift["client_id"]]
    start = datetime.fromisoformat(f"{shift['date']}T{shift['start']}")
    hours_notice = max(0.0, (start - sent_at).total_seconds() / 3600)
    p_accept = 0.45 + 2.0 * (cg["reliability"] - 0.9)
    p_accept += 0.15 if cg_id in client["past_caregivers"] else 0
    p_accept -= 0.012 * rules.miles(cg, client)
    p_accept -= 0.15 if hours_notice < 6 else 0
    after = rules.week_hours(world, cg_id) + rules.hours(shift)
    p_accept -= 0.1 if after > rules.OVERTIME_HOURS else 0
    p_accept = min(0.85, max(0.1, p_accept))
    x = r.random()
    if x < 0.12:
        intent = "silent"
    elif x < 0.12 + 0.08:
        intent = "question"
    elif x < 0.20 + 0.07:
        intent = "partial"
    elif r.random() < p_accept:
        intent = "accept"
    else:
        intent = "decline"
    text = {"accept": ACCEPT, "decline": DECLINE, "partial": PARTIAL, "question": QUESTION}.get(intent, [""])
    return {
        "intent": intent,
        "delay_min": r.choice([2, 4, 6, 9, 12, 18, 25, 35, 50]),
        "text": r.choice(text) if text != [""] else "",
        "after_question": "accept" if r.random() < p_accept else "decline",
        "after_question_text": "",
        "_r": r.random(),
    }


def answer_followup(plan: dict) -> tuple[str, str]:
    """A caregiver who asked a question answers the agent's follow-up."""
    r = random.Random(plan["_r"])
    if plan["after_question"] == "accept":
        return "accept", r.choice(AFTER_Q_ACCEPT)
    return "decline", r.choice(AFTER_Q_DECLINE)


class CaregiverSimulator:
    """Queues replies to offers and delivers them when the clock reaches them."""

    def __init__(self, seed: str = "sim"):
        self.seed = seed
        self.pending: list[tuple[datetime, str, int | None, str]] = []  # (due, caregiver_id, job_id, text)
        self.plans: dict[tuple[int, str], dict] = {}  # (job_id, caregiver_id) -> plan
        self.truth: dict[tuple[int, str], str] = {}  # final true intent per (job, caregiver)

    def on_offer(self, world, shift, cg_id, job_id, now: datetime) -> None:
        plan = plan_reply(world, shift, cg_id, now, self.seed)
        self.plans[(job_id, cg_id)] = plan
        self.truth[(job_id, cg_id)] = plan["intent"] if plan["intent"] != "question" else "unknown"
        if plan["intent"] != "silent":
            self.pending.append((now + timedelta(minutes=plan["delay_min"]), cg_id, job_id, plan["text"]))

    def on_agent_message(self, cg_id, job_id, now: datetime) -> None:
        """Agent texted a caregiver again (e.g. answering their question)."""
        plan = self.plans.get((job_id, cg_id))
        if not plan or plan["intent"] != "question" or plan.get("answered"):
            return
        plan["answered"] = True
        intent, text = answer_followup(plan)
        self.truth[(job_id, cg_id)] = intent
        self.pending.append((now + timedelta(minutes=3), cg_id, job_id, text))

    def dump(self) -> str:
        import json
        return json.dumps({
            "pending": [[d.isoformat(), cg, job, text] for d, cg, job, text in self.pending],
            "plans": [[j, cg, p] for (j, cg), p in self.plans.items()],
            "truth": [[j, cg, t] for (j, cg), t in self.truth.items()],
        })

    def load(self, raw: str) -> None:
        import json
        if not raw:
            return
        d = json.loads(raw)
        self.pending = [(datetime.fromisoformat(a), cg, job, text) for a, cg, job, text in d["pending"]]
        self.plans = {(j, cg): p for j, cg, p in d["plans"]}
        self.truth = {(j, cg): t for j, cg, t in d["truth"]}

    def next_due(self) -> datetime | None:
        return min((p[0] for p in self.pending), default=None)

    def due(self, now: datetime) -> list[tuple[str, int | None, str]]:
        ready = sorted([p for p in self.pending if p[0] <= now], key=lambda p: p[0])
        self.pending = [p for p in self.pending if p[0] > now]
        return [(cg, job, text) for _, cg, job, text in ready]
