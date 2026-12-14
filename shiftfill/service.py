"""The shift-filling agent as a running service.

Events come in (a caregiver's text, a coordinator decision, the clock moving); the agent for that
job wakes up, decides its next steps with tools, and goes back to waiting. The web app and the
evaluation both drive this same class.

Two engines use the SAME guarded tools:
  - "llm":   a model chooses which tool to call next (a real agent loop)
  - "rules": a fixed script (baseline, and the fallback when no API key is set)
"""
from __future__ import annotations

import contextlib
import json
import re
import threading
import traceback
from datetime import date, datetime, timedelta

from . import rules
from .agent import rules_find_shift
from .llm import QuotaExhausted, Usage
from .store import MODES, Store

MAX_TOTAL_OFFERS = 8
MAX_OUTSTANDING = 2
MAX_MODEL_CALLS = 40
WAIT_DEFAULT_MIN = 20
DEADLINE_BEFORE_START_MIN = 60   # if not filled this close to the start, a human takes over
OFFER_CUTOFF_BEFORE_START_MIN = 30
OFFER_EXPIRY_MIN = 60           # an offer with no reply this long expires, so the agent moves on

SYSTEM = """You are ShiftFill, the scheduling agent at a US home-care agency. You work through tools only.

Goal: when a caregiver cancels, get their shift covered by a suitable caregiver before it starts.

How to work:
1. find_my_shifts, then open_shift for the shift the text is about. If the text is not a cancellation,
   or you cannot tell which shift it means, escalate.
2. list_candidates. Everyone listed already passes the hard rules (skills, schedule, hours, distance).
   Choose using the playbook and the client notes it shows.
3. send_offer to the best candidate (two at once if the shift starts within 12 hours). Then call wait.
4. When replies arrive, read them carefully and call record_reply for each:
   - accept only a clear yes to the whole shift
   - "only the first 2 hours", "after 3" and similar are NOT acceptance: record decline
   - a question: answer it with send_message (day, time, distance; never the client's name, address or health
     details), record unclear, then wait
5. When someone accepted, call assign. If everyone declined or went quiet, offer the next best candidate.
6. If nobody suitable is left, escalate with a short reason.
Keep texts short and friendly. Never invent caregiver IDs. After sending offers or messages, always wait.

""" + rules.POLICY

TOOLS = [
    {"type": "function", "function": {"name": "find_my_shifts", "description":
        "Upcoming shifts of the caregiver who sent the text.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "open_shift", "description":
        "Mark one of the sender's shifts as open (they cancelled it).", "parameters": {"type": "object",
        "properties": {"shift_id": {"type": "string"}}, "required": ["shift_id"]}}},
    {"type": "function", "function": {"name": "list_candidates", "description":
        "Caregivers allowed to take the open shift, with playbook features, client notes and offer status.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "send_offer", "description":
        "Text a shift offer to one candidate.", "parameters": {"type": "object", "properties": {
            "caregiver_id": {"type": "string"}, "text": {"type": "string", "description": "SMS, under 300 chars"}},
        "required": ["caregiver_id", "text"]}}},
    {"type": "function", "function": {"name": "send_message", "description":
        "Text a caregiver who already has an offer (e.g. answer their question).", "parameters": {
        "type": "object", "properties": {"caregiver_id": {"type": "string"}, "text": {"type": "string"}},
        "required": ["caregiver_id", "text"]}}},
    {"type": "function", "function": {"name": "record_reply", "description":
        "Record what a caregiver's reply means.", "parameters": {"type": "object", "properties": {
            "caregiver_id": {"type": "string"},
            "decision": {"type": "string", "enum": ["accept", "decline", "unclear"]}},
        "required": ["caregiver_id", "decision"]}}},
    {"type": "function", "function": {"name": "assign", "description":
        "Give the shift to a caregiver who accepted.", "parameters": {"type": "object", "properties": {
            "caregiver_id": {"type": "string"}}, "required": ["caregiver_id"]}}},
    {"type": "function", "function": {"name": "wait", "description":
        "Stop until replies arrive or some minutes pass.", "parameters": {"type": "object", "properties": {
            "minutes": {"type": "integer", "description": "5-30, default 20"}}}}},
    {"type": "function", "function": {"name": "escalate", "description":
        "Hand this to a human coordinator.", "parameters": {"type": "object", "properties": {
            "reason": {"type": "string"}}, "required": ["reason"]}}},
]


DONE = ("filled", "needs_human", "closed")
BLOCKS = {"08:00": "12:00", "13:00": "17:00", "18:00": "22:00"}


class Stop(Exception):
    """A tool ended the agent's turn (waiting, approval needed, filled, escalated)."""


def _fmt_shift(store: Store, s: dict) -> str:
    d = date.fromisoformat(s["date"])
    rel = {0: " (today)", 1: " (tomorrow)"}.get((d - store.now().date()).days, "")
    return (f"{s['id']}: {d:%A %d %b}{rel} {s['start']}-{s['end']} with "
            f"{store.ref['clients_by_id'][s['client_id']]['name']}")


class Service:
    def __init__(self, store: Store, model_factory=None, simulator=None, persist_sim: bool = False):
        self.store = store
        self.model_factory = model_factory   # () -> chat model, used when engine == "llm"
        self.sim = simulator                 # CaregiverSimulator or None (real people reply)
        self.usage = Usage()
        self.persist_sim = persist_sim       # web app: keep queued simulated replies across restarts
        # Concurrency (live pilot): tools run under tool_lock so they never interleave with people's taps,
        # but the slow part (waiting for the model) holds no shared lock. One job runs one loop at a time.
        self.tool_lock = contextlib.nullcontext()
        self._job_locks: dict[int, threading.Lock] = {}
        self._job_locks_guard = threading.Lock()
        self.deadline_min = DEADLINE_BEFORE_START_MIN
        self.offer_cutoff_min = OFFER_CUTOFF_BEFORE_START_MIN
        if persist_sim and simulator is not None:
            simulator.load(store.meta("sim_state"))

    def save_sim(self) -> None:
        if self.persist_sim and self.sim is not None:
            self.store.set_meta("sim_state", self.sim.dump())

    # ================================================================ events in

    def inbound_sms(self, caregiver_id: str, text: str) -> int:
        """A caregiver texted the agency. Either a reply to an offer, or a new cancellation."""
        s = self.store
        if caregiver_id not in s.ref["caregivers_by_id"]:
            raise ValueError("unknown caregiver")
        mine = [j for j in s.jobs() if j["caregiver_id"] == caregiver_id and j["shift_id"]
                and j["status"] not in ("needs_human",)]
        if mine and re.match(r"\s*(wrong|that'?s wrong|not that one)\b", text, re.I):
            job_id = mine[0]["id"]
            s.add_message(caregiver_id, "in", text, job_id)
            s.unseen_replies(job_id)
            s.log(job_id, "caregiver", "reply", {"caregiver_id": caregiver_id, "text": text})
            try:
                self._escalate(job_id, "caregiver says the wrong shift was cancelled", actor="code")
            except Stop:
                pass
            return job_id
        job_id = s.active_job_for_offer(caregiver_id)
        if job_id:
            s.add_message(caregiver_id, "in", text, job_id)
            s.log(job_id, "caregiver", "reply", {"caregiver_id": caregiver_id, "text": text})
            self._resume(job_id)
            return job_id
        engine = s.meta("engine", "rules")
        job_id = s.create_job(caregiver_id, text, engine)
        s.add_message(caregiver_id, "in", text, job_id)
        s.unseen_replies(job_id)  # the cancellation itself is not a reply to an offer
        s.log(job_id, "caregiver", "new_text", {"caregiver_id": caregiver_id, "text": text})
        self._run(job_id, self._first_prompt(job_id))
        return job_id

    def decide(self, approval_id: int, approved: bool, by: str = "coordinator", note: str = "") -> None:
        s = self.store
        a = s.approval(approval_id)
        if not a or a["status"] != "pending":
            raise ValueError("approval not pending")
        s.decide_approval(approval_id, approved, by, note)
        job_id, p = a["job_id"], a["payload"]
        s.log(job_id, "coordinator", f"{a['kind']}_{'approved' if approved else 'rejected'}",
              {"caregiver_id": p["caregiver_id"], "note": note})
        job = s.job(job_id)
        if job["status"] in DONE:
            return
        if a["kind"] == "offer":
            offer = s.offer_for(job_id, p["caregiver_id"])
            if approved:
                self._deliver_offer(job_id, offer)
                event = f"Coordinator approved your offer to {p['caregiver_id']}; it was sent."
            else:
                s.update_offer(offer["id"], status="rejected")
                event = f"Coordinator rejected the offer to {p['caregiver_id']}" + (f": {note}" if note else ".")
        else:
            if approved:
                self._finalize(job_id, p["caregiver_id"])
                return
            event = f"Coordinator rejected assigning {p['caregiver_id']}" + (f": {note}" if note else ".")
            offer = s.offer_for(job_id, p["caregiver_id"])
            if offer:
                s.update_offer(offer["id"], status="withdrawn")
        s.update_job(job_id, status="running")
        self._run(job_id, "\n".join([event, *self._reply_lines(job_id)]))

    def tick(self, minutes: float | None = None, until: datetime | None = None) -> None:
        """Move the clock; deliver simulated replies, wake waiting jobs, escalate jobs past the deadline."""
        s = self.store
        target = until or (s.now() + timedelta(minutes=minutes or 0))
        for _ in range(500):  # safety cap
            nxt = [t for t in [self.sim.next_due() if self.sim else None, self._next_wake()] if t]
            step_to = min([t for t in nxt if t <= target], default=None)
            if step_to is None:
                break
            if step_to > s.now():
                s.set_clock(step_to)
            self._process_due()
        if target > s.now():
            s.set_clock(target)
        self._process_due()

    def _process_due(self) -> None:
        s = self.store
        if self.sim:
            due = self.sim.due(s.now())
            if due:
                self.save_sim()
            for cg, job_id, text in due:
                if s.active_job_for_offer(cg) == job_id:
                    self.inbound_sms(cg, text)
        for j in s.jobs("waiting"):
            if j["wake_at"] and datetime.fromisoformat(j["wake_at"]) <= s.now():
                self._resume(j["id"], timed_out=True)
        for j in s.jobs():
            if j["status"] in DONE or not j["shift_id"]:
                continue
            sh = s.shift(j["shift_id"])
            start = datetime.fromisoformat(f"{sh['date']}T{sh['start']}")
            if s.now() >= start - timedelta(minutes=self.deadline_min):
                try:
                    self._escalate(j["id"], "nobody accepted before the start" if self.deadline_min == 0
                               else "not filled 1 hour before the start", actor="code")
                except Stop:
                    pass

    def _next_wake(self) -> datetime | None:
        times = []
        for j in self.store.jobs():
            if j["status"] == "waiting" and j["wake_at"]:
                times.append(datetime.fromisoformat(j["wake_at"]))
            if j["status"] not in DONE and j["shift_id"]:
                sh = self.store.shift(j["shift_id"])
                times.append(datetime.fromisoformat(f"{sh['date']}T{sh['start']}")
                             - timedelta(minutes=self.deadline_min))
        return min(times, default=None)

    # ================================================================ running the agent

    def _first_prompt(self, job_id: int) -> str:
        s = self.store
        job = s.job(job_id)
        cg = s.ref["caregivers_by_id"][job["caregiver_id"]]
        return (f"Now: {s.now():%A %d %b %Y %H:%M}. Autonomy mode: {MODES[s.meta('mode')]}.\n"
                f"New text from caregiver {cg['name']} ({cg['id']}): \"{job['inbound']}\"")

    def _resume(self, job_id: int, timed_out: bool = False) -> None:
        s = self.store
        job = s.job(job_id)
        if job["status"] in ("filled", "needs_human", "closed", "approval"):
            return
        replies = self._reply_lines(job_id)
        lines = [f"Now: {s.now():%a %d %b %H:%M}.", *replies]
        expired = self._expire_offers(job_id)
        if expired:
            lines.append(f"No reply in {OFFER_EXPIRY_MIN} minutes, so these offers expired: {', '.join(expired)}. "
                         f"Offer the next best candidate, or escalate if nobody is left.")
        if not replies and not expired:
            if not timed_out:
                return
            waiting = [o["caregiver_id"] for o in s.offers(job_id) if o["status"] == "sent"]
            lines.append("No new replies." + (f" Still no answer from: {', '.join(waiting)}." if waiting else ""))
        if job["shift_id"]:
            sh = s.shift(job["shift_id"])
            lines.append(f"The shift starts {sh['date']} {sh['start']}.")
        s.update_job(job_id, status="running", wake_at=None)
        self._run(job_id, "\n".join(lines))

    def _expire_offers(self, job_id: int) -> list[str]:
        s, out = self.store, []
        for o in s.offers(job_id):
            if o["status"] == "sent" and not o["reply"] and o["sent_at"] and \
                    s.now() - datetime.fromisoformat(o["sent_at"]) >= timedelta(minutes=OFFER_EXPIRY_MIN):
                s.update_offer(o["id"], status="expired", reply="(no reply)")
                s.add_message(o["caregiver_id"], "out", "No worries, this shift offer has been withdrawn.", job_id)
                s.log(job_id, "code", "offer_expired", {"caregiver_id": o["caregiver_id"]})
                out.append(o["caregiver_id"])
        return out

    def _reply_lines(self, job_id: int) -> list[str]:
        out = []
        for m in self.store.unseen_replies(job_id):
            name = self.store.ref["caregivers_by_id"][m["caregiver_id"]]["name"]
            out.append(f"Reply from {m['caregiver_id']} ({name}) at {m['ts'][11:]}: \"{m['text']}\"")
        return out

    def _job_lock(self, job_id: int) -> threading.Lock:
        with self._job_locks_guard:
            return self._job_locks.setdefault(job_id, threading.Lock())

    def _run(self, job_id: int, event_text: str) -> None:
        with self._job_lock(job_id):
            self._run_unlocked(job_id, event_text)

    def _run_unlocked(self, job_id: int, event_text: str) -> None:
        engine = self.store.job(job_id)["engine"]
        try:
            if engine == "llm":
                self._run_llm(job_id, event_text)
            else:
                self._run_rules(job_id)
        except Stop:
            pass
        except QuotaExhausted:
            self.store.log(job_id, "code", "error", {"error": "model quota used up; job paused"})
            self.store.update_job(job_id, status="waiting",
                                  wake_at=(self.store.now() + timedelta(minutes=WAIT_DEFAULT_MIN)).isoformat(timespec="minutes"))
            raise
        except Exception as e:  # never leave a job stuck silently
            self.store.log(job_id, "code", "error", {"error": str(e), "trace": traceback.format_exc()[-600:]})
            try:
                self._escalate(job_id, f"agent error: {e}", actor="code")
            except Stop:
                pass

    def _run_llm(self, job_id: int, event_text: str) -> None:
        s = self.store
        job = s.job(job_id)
        conv = job["conversation"] or [{"role": "system", "content": SYSTEM}]
        conv.append({"role": "user", "content": event_text})
        model = self.model_factory()
        nudged = False
        try:
            while True:
                if s.job(job_id)["steps"] >= MAX_MODEL_CALLS:
                    self._escalate(job_id, "step limit reached", actor="code")
                msg, u = model.chat_tools(self._pruned(conv), TOOLS)
                self.usage.add(u)
                s.update_job(job_id, steps=s.job(job_id)["steps"] + 1)
                conv.append(msg)
                if msg.get("content"):
                    s.log(job_id, "agent", "thought", msg["content"][:500])
                calls = msg.get("tool_calls") or []
                if not calls:
                    if nudged:
                        self._wait(job_id, WAIT_DEFAULT_MIN)
                    nudged = True
                    conv.append({"role": "user", "content": "Use a tool (call wait if there is nothing to do)."})
                    continue
                stop = False
                for c in calls:
                    name = c["function"]["name"]
                    try:
                        args = json.loads(c["function"]["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    try:
                        result = self.call_tool(job_id, name, args)
                    except Stop as st:
                        result, stop = str(st), True
                    conv.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(result)[:4000]})
                if stop:
                    raise Stop()
        finally:
            s.update_job(job_id, conversation=conv)

    @staticmethod
    def _pruned(conv: list[dict], keep_last: int = 8) -> list[dict]:
        """Send old tool results in short form; the model can call list_candidates again for fresh data."""
        cut = len(conv) - keep_last
        out = []
        for i, m in enumerate(conv):
            if m["role"] == "tool" and i < cut and len(m["content"]) > 200:
                m = {**m, "content": m["content"][:160] + ' ..."(older result shortened)"'}
            out.append(m)
        return out

    # ================================================================ tools (guardrails live here)

    def call_tool(self, job_id: int, name: str, args: dict):
        with self.tool_lock:
            if self.store.job(job_id)["status"] in DONE:  # e.g. someone accepted from the map meanwhile
                raise Stop("This job is already finished.")
            return self._call_tool(job_id, name, args)

    def _call_tool(self, job_id: int, name: str, args: dict):
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            out = {"error": f"unknown tool {name}"}
        else:
            try:
                out = fn(job_id, **args)
            except Stop as st:
                self.store.log(job_id, "agent", name, {"args": args, "result": str(st)})
                raise
            except TypeError as e:
                out = {"error": f"bad arguments: {e}"}
            except ValueError as e:  # guardrail refusal
                out = {"refused": str(e)}
        self.store.log(job_id, "agent", name, {"args": args, "result": out})
        if isinstance(out, dict) and "refused" in out:
            self.store.log(job_id, "guardrail", "blocked", {"tool": name, "args": args, "why": out["refused"]})
        return out

    # ================================================================ app actions (caregiver and family apps)

    def app_cancel(self, caregiver_id: str, shift_id: str, reason: str = "") -> int:
        """A caregiver cancels one of their visits in the app. No guessing: the visit is known."""
        s = self.store
        sh = s.shift(shift_id)
        if not sh or sh["caregiver_id"] != caregiver_id:
            raise ValueError("that visit is not yours")
        if datetime.fromisoformat(f"{sh['date']}T{sh['start']}") <= s.now():
            raise ValueError("that visit has already started")
        text = f"Cancelled in the app" + (f": {reason}" if reason else "")
        job_id = s.create_job(caregiver_id, text, s.meta("engine", "rules"))
        s.add_message(caregiver_id, "in", text, job_id)
        s.unseen_replies(job_id)
        s.log(job_id, "caregiver", "new_text", {"caregiver_id": caregiver_id, "text": text})
        self.call_tool(job_id, "open_shift", {"shift_id": shift_id})
        self._run(job_id, f"Now: {s.now():%A %d %b %Y %H:%M}. Autonomy mode: {MODES[s.meta('mode')]}.\n"
                          f"Caregiver {caregiver_id} cancelled {_fmt_shift(s, sh)} in the app ({reason or 'no reason'}). "
                          f"The shift is already open. Get it covered: list_candidates, then send offers.")
        return job_id

    def family_request(self, client_id: str, day: str, start: str, note: str = "") -> tuple[str, int]:
        """The client's family asks for an extra visit. It starts open, and the agent finds someone."""
        s = self.store
        if client_id not in s.ref["clients_by_id"]:
            raise ValueError("unknown client")
        if start not in BLOCKS:
            raise ValueError("visits start at 08:00, 13:00 or 18:00")
        when = datetime.fromisoformat(f"{day}T{start}")
        if when <= s.now() + timedelta(hours=2):
            raise ValueError("visits must be requested at least 2 hours ahead")
        if when.date() > (datetime.fromisoformat(s.ref["week_start"]) + timedelta(days=6)).date():
            raise ValueError("the demo schedule only covers this week")
        if any(x["client_id"] == client_id and x["date"] == day and x["start"] == start and x["status"] != "cancelled"
               for x in s.world()["shifts"]):
            raise ValueError("there is already a visit at that time")
        sid = s.add_shift(client_id, day, start, BLOCKS[start])
        if note:
            old = s.notes(client_id)
            s.set_notes(client_id, (old + " " if old else "") + note)
        text = f"Family requested a visit on {when:%a %d %b} {start}"
        job_id = s.create_job(None, text, s.meta("engine", "rules"))
        s.update_job(job_id, shift_id=sid)
        s.log(job_id, "family", "visit_requested", {"client_id": client_id, "shift_id": sid})
        self._run(job_id, f"Now: {s.now():%A %d %b %Y %H:%M}. Autonomy mode: {MODES[s.meta('mode')]}.\n"
                          f"The family of {s.ref['clients_by_id'][client_id]['name']} requested a new visit: "
                          f"{_fmt_shift(s, s.shift(sid))}. It is open. Get it covered: list_candidates, then send offers.")
        return sid, job_id

    def family_cancel(self, shift_id: str, client_id: str) -> None:
        s = self.store
        sh = s.shift(shift_id)
        if not sh or sh["client_id"] != client_id:
            raise ValueError("that visit is not on this client's schedule")
        if sh["status"] == "cancelled":
            raise ValueError("already cancelled")
        if datetime.fromisoformat(f"{sh['date']}T{sh['start']}") <= s.now():
            raise ValueError("that visit has already started")
        d = date.fromisoformat(sh["date"])
        if sh["caregiver_id"]:
            s.add_message(sh["caregiver_id"], "out",
                          f"Heads up: the family cancelled the {d:%a %d %b} {sh['start']}-{sh['end']} visit. "
                          f"You're free at that time.")
        job = s.job_for_shift(shift_id)
        if job and job["status"] not in DONE:
            for o in s.offers(job["id"]):
                if o["status"] in ("sent", "pending_approval", "accepted"):
                    s.update_offer(o["id"], status="withdrawn")
                    s.add_message(o["caregiver_id"], "out", "Thanks! This visit is no longer needed.", job["id"])
            for a in s.approvals(job_id=job["id"]):
                s.decide_approval(a["id"], False, "system", "family cancelled the visit")
            s.update_job(job["id"], status="closed", outcome="family cancelled the visit", wake_at=None)
        s.update_shift(shift_id, status="cancelled", caregiver_id=None)
        s.log(job["id"] if job else None, "family", "visit_cancelled", {"shift_id": shift_id})

    def respond_offer(self, caregiver_id: str, accept: bool, text: str = "") -> int:
        """Accept or decline an offer with a button in the app; it arrives like any reply."""
        job_id = self.store.active_job_for_offer(caregiver_id)
        if not job_id:
            raise ValueError("no open offer for you right now")
        msg = text or ("Yes, I'll take it (accepted in the app)" if accept else "Sorry, I can't (declined in the app)")
        return self.inbound_sms(caregiver_id, msg)

    def claim(self, caregiver_id: str, shift_id: str) -> str:
        """A caregiver picks an open visit from the map. Same hard rules; the coordinator still confirms."""
        s = self.store
        sh = s.shift(shift_id)
        if not sh or sh["status"] not in ("open", "needs_human") or sh["caregiver_id"]:
            raise ValueError("that visit is no longer open")
        job = s.job_for_shift(shift_id)
        if caregiver_id in s.cancellers(shift_id):
            raise ValueError("you cancelled this visit")
        why = rules.check(s.world(), sh, s.ref["caregivers_by_id"][caregiver_id])
        if why:
            raise ValueError("you can't take this visit: " + "; ".join(why))
        if job and job["status"] == "approval":
            raise ValueError("someone is already being confirmed for this visit")
        if not job or job["status"] in DONE:
            job_id = s.create_job(None, "Claimed from the map", s.meta("engine", "rules"))
            s.update_job(job_id, shift_id=shift_id, status="running")
            s.update_shift(shift_id, status="open")
        else:
            job_id = job["id"]
        offer = s.offer_for(job_id, caregiver_id)
        if offer:
            s.update_offer(offer["id"], status="accepted", reply="Claimed in the app", replied_at=s.now_s())
        else:
            oid = s.add_offer(job_id, shift_id, caregiver_id, "Claimed from the map", "sent")
            s.update_offer(oid, status="accepted", reply="Claimed in the app", replied_at=s.now_s())
        s.add_message(caregiver_id, "in", "I'll take this visit (claimed from the map)", job_id)
        s.unseen_replies(job_id)
        s.log(job_id, "caregiver", "claimed", {"caregiver_id": caregiver_id, "shift_id": shift_id})
        if s.meta("mode") == "auto":
            self._finalize(job_id, caregiver_id)
            return "confirmed"
        s.add_approval(job_id, "assign", {"caregiver_id": caregiver_id, "shift_id": shift_id})
        s.update_job(job_id, status="approval", wake_at=None)
        return "waiting for the coordinator"

    def _job_shift(self, job_id: int) -> dict:
        job = self.store.job(job_id)
        if not job["shift_id"]:
            raise ValueError("no shift is open yet; call find_my_shifts and open_shift first")
        return self.store.shift(job["shift_id"])

    def t_find_my_shifts(self, job_id: int):
        s = self.store
        cg = s.job(job_id)["caregiver_id"]
        rows = [x for x in s.world()["shifts"] if x["caregiver_id"] == cg
                and datetime.fromisoformat(f"{x['date']}T{x['start']}") > s.now()]
        rows.sort(key=lambda x: (x["date"], x["start"]))
        return {"now": f"{s.now():%A %d %b %Y %H:%M}", "shifts": [_fmt_shift(s, x) for x in rows]}

    def t_open_shift(self, job_id: int, shift_id: str):
        s = self.store
        job = s.job(job_id)
        sh = s.shift(shift_id)
        if job["shift_id"]:
            raise ValueError(f"this job already opened {job['shift_id']}")
        if not sh or sh["caregiver_id"] != job["caregiver_id"]:
            raise ValueError("that shift does not belong to the caregiver who texted")
        if datetime.fromisoformat(f"{sh['date']}T{sh['start']}") <= s.now():
            raise ValueError("that shift has already started")
        s.update_shift(shift_id, caregiver_id=None, status="open")
        s.update_job(job_id, shift_id=shift_id)
        d = date.fromisoformat(sh["date"])
        ack = (f"Got it: your {d:%a %d %b} {sh['start']}-{sh['end']} shift is cancelled and we'll find cover. "
               f"Reply WRONG if that's not the shift you meant. Take care!")
        s.add_message(job["caregiver_id"], "out", ack, job_id)
        return {"opened": _fmt_shift(s, sh), "cancelled_by": job["caregiver_id"]}

    def _can_do(self, cg_id: str) -> str:
        sk = self.store.ref["caregivers_by_id"].get(cg_id, {}).get("skills", [])
        return (" | can help with: " + ", ".join(k.removeprefix("other:").replace("_", " ") for k in sk)) if sk else ""

    def _dist(self, miles: float) -> str:
        return f"{miles * 1.609:.1f} km" if getattr(self.store, "live", False) else f"{miles} mi"

    def _allowed(self, job_id: int) -> list[dict]:
        s = self.store
        sh = self._job_shift(job_id)
        cands, _ = rules.filter_candidates(s.world(), sh)
        gone = s.cancellers(sh["id"]) | {s.job(job_id)["caregiver_id"]}  # never re-offer to anyone who cancelled it
        out = [c for c in cands if c["id"] not in gone]
        if getattr(s, "live", False):  # live pilot: only people who are online in the app right now
            online = s.online_ids()
            out = [c for c in out if c["id"] in online]
        return out

    def t_list_candidates(self, job_id: int):
        s = self.store
        sh = self._job_shift(job_id)
        status = {o["caregiver_id"]: o["status"] for o in s.offers(job_id)}
        online = s.online_ids()
        rows = []
        for c in self._allowed(job_id):
            rows.append(f"{c['id']} {c['name']}{' (online in the app now)' if c['id'] in online else ''} | "
                        f"knows client: {'yes' if c['worked_with_client'] else 'no'} | "
                        f"{self._dist(c['miles'])} | {c['hours_after']:.0f}h{' OVERTIME' if c['overtime'] else ''} | "
                        f"rel {c['reliability']:.2f} | {'/'.join(c['languages'])} | offer: {status.get(c['id'], 'none')}"
                        + (self._can_do(c["id"]) if getattr(s, "live", False) else ""))
        return {"shift": _fmt_shift(s, sh), "client_notes": s.notes(sh["client_id"]) or "(none)",
                "candidates": rows}

    def t_send_offer(self, job_id: int, caregiver_id: str, text: str):
        s = self.store
        sh = self._job_shift(job_id)
        allowed = {c["id"] for c in self._allowed(job_id)}
        if caregiver_id not in allowed:
            raise ValueError(f"{caregiver_id} is not an allowed candidate for this shift")
        offers = s.offers(job_id)
        if any(o["caregiver_id"] == caregiver_id for o in offers):
            raise ValueError(f"{caregiver_id} was already offered this shift")
        if len(offers) >= MAX_TOTAL_OFFERS:
            raise ValueError(f"offer limit reached ({MAX_TOTAL_OFFERS}); escalate instead")
        outstanding = [o for o in offers if o["status"] in ("sent", "pending_approval")]
        if len(outstanding) >= MAX_OUTSTANDING:
            raise ValueError(f"{len(outstanding)} offers are already waiting for answers; wait first")
        start = datetime.fromisoformat(f"{sh['date']}T{sh['start']}")
        if s.now() > start - timedelta(minutes=self.offer_cutoff_min):
            raise ValueError("too close to the start to send offers; escalate")
        text = self._clean_text(sh, text)
        if s.meta("mode") == "approve_offers":
            s.add_offer(job_id, sh["id"], caregiver_id, text, "pending_approval")
            s.add_approval(job_id, "offer", {"caregiver_id": caregiver_id, "text": text, "shift_id": sh["id"]})
            s.update_job(job_id, status="approval")
            raise Stop(f"Offer to {caregiver_id} is waiting for coordinator approval. Your turn ends here.")
        oid = s.add_offer(job_id, sh["id"], caregiver_id, text, "pending_approval")
        self._deliver_offer(job_id, s.offer_for(job_id, caregiver_id) | {"id": oid})
        return {"sent": True, "to": caregiver_id}

    def _clean_text(self, sh: dict, text: str) -> str:
        text = (text or "").strip()
        client = self.store.ref["clients_by_id"][sh["client_id"]]
        last = client["name"].split()[-1]
        if re.search(rf"\b{re.escape(last)}\b", text, re.I):
            raise ValueError("texts must not include the client's name")
        if not text or len(text) > 320:
            raise ValueError("text must be 1-320 characters")
        return text

    def _deliver_offer(self, job_id: int, offer: dict) -> None:
        s = self.store
        s.update_offer(offer["id"], status="sent", sent_at=s.now_s())
        s.add_message(offer["caregiver_id"], "out", offer["text"], job_id)
        if self.sim and offer["caregiver_id"] not in s.online_ids():
            self.sim.on_offer(s.world(), s.shift(offer["shift_id"]), offer["caregiver_id"], job_id, s.now())
            self.save_sim()

    def t_send_message(self, job_id: int, caregiver_id: str, text: str):
        s = self.store
        sh = self._job_shift(job_id)
        offer = s.offer_for(job_id, caregiver_id)
        if not offer or offer["status"] not in ("sent",):
            raise ValueError("you can only message caregivers with an open offer")
        text = self._clean_text(sh, text)
        s.add_message(caregiver_id, "out", text, job_id)
        if self.sim and caregiver_id not in s.online_ids():
            self.sim.on_agent_message(caregiver_id, job_id, s.now())
            self.save_sim()
        return {"sent": True}

    def t_record_reply(self, job_id: int, caregiver_id: str, decision: str):
        s = self.store
        offer = s.offer_for(job_id, caregiver_id)
        if not offer or offer["status"] not in ("sent", "accepted"):
            raise ValueError("no open offer to that caregiver")
        replies = [m for m in s.messages(caregiver_id, job_id) if m["direction"] == "in"
                   and offer["sent_at"] and m["ts"] >= offer["sent_at"]]
        if not replies:
            raise ValueError("that caregiver has not replied to the offer yet")
        if decision not in ("accept", "decline", "unclear"):
            raise ValueError("decision must be accept, decline or unclear")
        status = {"accept": "accepted", "decline": "declined", "unclear": "sent"}[decision]
        s.update_offer(offer["id"], status=status, reply=replies[-1]["text"], replied_at=replies[-1]["ts"])
        return {"recorded": decision}

    def t_assign(self, job_id: int, caregiver_id: str):
        s = self.store
        sh = self._job_shift(job_id)
        offer = s.offer_for(job_id, caregiver_id)
        if not offer or offer["status"] != "accepted":
            raise ValueError(f"{caregiver_id} has not accepted (record_reply accept first)")
        if caregiver_id not in {c["id"] for c in self._allowed(job_id)}:
            raise ValueError(f"{caregiver_id} no longer passes the hard rules")
        if s.meta("mode") in ("approve_offers", "approve_assignment"):
            s.add_approval(job_id, "assign", {"caregiver_id": caregiver_id, "shift_id": sh["id"]})
            s.update_job(job_id, status="approval")
            raise Stop(f"Assigning {caregiver_id} is waiting for coordinator approval. Your turn ends here.")
        self._finalize(job_id, caregiver_id)
        raise Stop(f"Assigned {caregiver_id}. Job complete.")

    def t_wait(self, job_id: int, minutes: int = WAIT_DEFAULT_MIN):
        self._wait(job_id, minutes)

    def _wait(self, job_id: int, minutes: int) -> None:
        minutes = max(5, min(30, int(minutes or WAIT_DEFAULT_MIN)))
        wake = self.store.now() + timedelta(minutes=minutes)
        self.store.update_job(job_id, status="waiting", wake_at=wake.isoformat(timespec="minutes"))
        raise Stop(f"Waiting up to {minutes} minutes for replies.")

    def t_escalate(self, job_id: int, reason: str):
        self._escalate(job_id, reason, actor="agent")

    # ================================================================ endings

    def _escalate(self, job_id: int, reason: str, actor: str) -> None:
        s = self.store
        job = s.job(job_id)
        if job["status"] in DONE:
            raise Stop("job already closed")
        for o in s.offers(job_id):
            if o["status"] in ("sent", "pending_approval", "accepted"):
                s.update_offer(o["id"], status="withdrawn")
                if o["status"] != "pending_approval":
                    s.add_message(o["caregiver_id"], "out", "Thanks! This shift has been handled, no action needed.",
                                  job_id)
        for a in s.approvals(job_id=job_id):
            s.decide_approval(a["id"], False, "system", "job escalated")
        if job["shift_id"]:
            s.update_shift(job["shift_id"], status="needs_human")
        elif job["caregiver_id"]:  # nothing was opened: tell the sender a person will follow up
            s.add_message(job["caregiver_id"], "out",
                          "Thanks for your message. A coordinator will get back to you shortly.", job_id)
        s.update_job(job_id, status="needs_human", outcome=reason, wake_at=None)
        s.log(job_id, actor, "escalated", {"reason": reason})
        raise Stop(f"Escalated to a human: {reason}")

    def _finalize(self, job_id: int, caregiver_id: str) -> None:
        s = self.store
        job = s.job(job_id)
        sh = s.shift(job["shift_id"])
        s.update_shift(sh["id"], caregiver_id=caregiver_id, status="filled")
        d = date.fromisoformat(sh["date"])
        for o in s.offers(job_id):
            if o["caregiver_id"] == caregiver_id:
                s.update_offer(o["id"], status="accepted")
                s.add_message(caregiver_id, "out",
                              f"Confirmed: the shift on {d:%a %d %b} {sh['start']}-{sh['end']} is yours. Thank you!",
                              job_id)
            elif o["status"] in ("sent", "pending_approval", "accepted"):
                s.update_offer(o["id"], status="withdrawn")
                s.add_message(o["caregiver_id"], "out", "Thanks! This shift has been filled, no action needed.", job_id)
        s.update_job(job_id, status="filled", outcome=f"assigned {caregiver_id}", wake_at=None)
        s.log(job_id, "code", "filled", {"caregiver_id": caregiver_id, "shift_id": sh["id"]})

    # ================================================================ rules engine (baseline)

    YES = re.compile(r"\b(yes|yeah|yep|sure|ok|okay|count me in|i'?m in|i'?ll (be there|take|cover))\b", re.I)
    NO = re.compile(r"\b(no|not|can'?t|cannot|busy|sorry|pass|only|half|after)\b", re.I)

    def _run_rules(self, job_id: int) -> None:
        s = self.store
        job = s.job(job_id)
        if not job["shift_id"]:
            case = {"case_id": str(job_id), "caregiver_id": job["caregiver_id"], "sent_at": job["created_at"],
                    "message": job["inbound"]}
            view = s.world()
            sid = rules_find_shift(view, case)
            self.call_tool(job_id, "find_my_shifts", {})
            if not sid:
                self.call_tool(job_id, "escalate", {"reason": "could not match the text to a shift"})
            self.call_tool(job_id, "open_shift", {"shift_id": sid})
        # read replies
        for o in s.offers(job_id):
            if o["status"] != "sent":
                continue
            replies = [m for m in s.messages(o["caregiver_id"], job_id)
                       if m["direction"] == "in" and o["sent_at"] and m["ts"] >= o["sent_at"]]
            if not replies:
                continue
            t = replies[-1]["text"]
            if o["reply"] == t:
                continue
            if "?" in t:
                sh = s.shift(job["shift_id"] or s.job(job_id)["shift_id"])
                d = date.fromisoformat(sh["date"])
                s.update_offer(o["id"], reply=t)
                self.call_tool(job_id, "send_message", {"caregiver_id": o["caregiver_id"], "text":
                    f"It's {d:%a %d %b} {sh['start']}-{sh['end']}, the full shift. Can you take it? Reply YES or NO."})
                continue
            decision = "decline" if self.NO.search(t) else ("accept" if self.YES.search(t) else "unclear")
            self.call_tool(job_id, "record_reply", {"caregiver_id": o["caregiver_id"], "decision": decision})
            if decision == "unclear":
                s.update_offer(o["id"], reply=t)
        accepted = [o for o in s.offers(job_id) if o["status"] == "accepted"]
        if accepted:
            self.call_tool(job_id, "assign", {"caregiver_id": accepted[0]["caregiver_id"]})
        # silent offers after a timeout count as no
        offers = s.offers(job_id)
        outstanding = [o for o in offers if o["status"] in ("sent", "pending_approval")]
        job = s.job(job_id)
        if outstanding and job["wake_at"] is None and job["status"] == "running" and job["steps"] > 0:
            for o in outstanding:
                if o["status"] == "sent" and o["sent_at"] and \
                        s.now() - datetime.fromisoformat(o["sent_at"]) >= timedelta(minutes=WAIT_DEFAULT_MIN):
                    s.update_offer(o["id"], status="declined", reply="(no reply)")
            outstanding = [o for o in s.offers(job_id) if o["status"] in ("sent", "pending_approval")]
        s.update_job(job_id, steps=job["steps"] + 1)
        if not outstanding:
            sh = s.shift(job["shift_id"])
            start = datetime.fromisoformat(f"{sh['date']}T{sh['start']}")
            n = 2 if start - s.now() < timedelta(hours=12) else 1
            offered = {o["caregiver_id"] for o in s.offers(job_id)}
            ranked = [c for c in sorted(self._allowed(job_id), key=rules.structured_score, reverse=True)
                      if c["id"] not in offered]
            if not ranked or len(offered) >= MAX_TOTAL_OFFERS:
                self.call_tool(job_id, "escalate", {"reason": "no candidates left"})
            d = date.fromisoformat(sh["date"])
            for c in ranked[:n]:
                self.call_tool(job_id, "send_offer", {"caregiver_id": c["id"], "text":
                    f"Hi {c['name'].split()[0]}, can you cover a visit {d:%a %d %b} {sh['start']}-{sh['end']}, "
                    f"about {self._dist(c['miles'])} from you? Reply YES or NO."})
        self.call_tool(job_id, "wait", {"minutes": WAIT_DEFAULT_MIN})
