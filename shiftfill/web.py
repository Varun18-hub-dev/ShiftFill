"""ShiftFill web app: coordinator dashboard, caregiver phone, JSON API.

uvicorn shiftfill.web:app --reload        then open http://127.0.0.1:8000
API docs at /docs (for automated testers).
"""
from __future__ import annotations

import json
import os
import threading
from datetime import date, datetime
from pathlib import Path

import time
from collections import defaultdict, deque

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from .llm import ChatModel
from .service import Service
from .simulator import CaregiverSimulator
from .store import MODES, Store

ROOT = Path(__file__).resolve().parents[1]
DB = os.getenv("SHIFTFILL_DB", str(ROOT / "data" / "shiftfill.db"))

store = Store(DB, world_path=ROOT / "data" / "world.json")
# Public deployment settings (all optional)
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")                 # required for "Reset demo" when set
FEEDBACK_URL = os.getenv("FEEDBACK_URL", "")               # e.g. a Google Form, shown in the header
MAX_LLM_CALLS_PER_DAY = int(os.getenv("MAX_LLM_CALLS_PER_DAY", "1500"))
TEXTS_PER_HOUR_PER_IP = int(os.getenv("TEXTS_PER_HOUR_PER_IP", "40"))
if os.getenv("DEFAULT_ENGINE") and not store.meta("engine_set_by_env"):
    store.set_meta("engine", os.getenv("DEFAULT_ENGINE"))
    store.set_meta("engine_set_by_env", "1")
_hits: dict[str, deque] = defaultdict(deque)


def rate_limit(request: Request) -> None:
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0]
    q, now = _hits[ip], time.time()
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= TEXTS_PER_HOUR_PER_IP:
        raise HTTPException(429, "Too many texts from you this hour. Please wait a bit.")
    q.append(now)


def llm_budget_left() -> bool:
    day = store.now().date().isoformat() + "|" + time.strftime("%Y-%m-%d")
    if store.meta("llm_day") != day:
        store.set_meta("llm_day", day)
        store.set_meta("llm_calls_base", str(service.usage.calls))
    return service.usage.calls - int(store.meta("llm_calls_base") or 0) < MAX_LLM_CALLS_PER_DAY
sim = CaregiverSimulator("demo")
_model = None


def model_factory():
    global _model
    if _model is None:
        _model = ChatModel(os.getenv("LLM_PROVIDER", "groq"))
    return _model


service = Service(store, model_factory=model_factory,
                  simulator=sim if store.meta("simulate_caregivers") == "1" else None, persist_sim=True)
if store.meta("simulate_caregivers") != "1":
    sim.load(store.meta("sim_state"))
CLOCK_SPEEDS = {"0": "Paused (use the buttons)", "1": "Real time", "10": "10x (1 min = 10 demo min)",
                "30": "30x (1 min = 30 demo min)"}
if not store.meta("clock_speed"):
    store.set_meta("clock_speed", os.getenv("CLOCK_SPEED", "10"))
TICK_SECONDS = 5


def _ticker() -> None:
    """Moves the demo clock on its own, so replies and timeouts happen without pressing buttons."""
    while True:
        time.sleep(TICK_SECONDS)
        speed = float(store.meta("clock_speed") or 0)
        if speed <= 0 or not busy.acquire(blocking=False):
            continue
        try:
            service.tick(minutes=TICK_SECONDS * speed / 60)
        except Exception as e:
            store.log(None, "code", "error", {"error": f"clock: {e}"})
        finally:
            busy.release()


if os.getenv("SHIFTFILL_TICKER", "1") == "1":
    threading.Thread(target=_ticker, daemon=True).start()
busy = threading.Lock()   # one agent action at a time
templates = Jinja2Templates(directory=str(ROOT / "shiftfill" / "templates"))
templates.env.globals["feedback_url"] = FEEDBACK_URL
app = FastAPI(title="ShiftFill", description="Open-shift agent for home care. All data is synthetic.")


def seed_notes() -> None:
    for f in ["cases_dev.json", "cases_test.json"]:
        for c in json.loads((ROOT / "data" / f).read_text()):
            if c["notes"]:
                sh = store.shift(c["gold"]["shift_id"])
                store.set_notes(sh["client_id"], c["notes"])


if not store.db.execute("SELECT 1 FROM client_notes LIMIT 1").fetchone():
    seed_notes()


def run_bg(fn, *args) -> None:
    """Agent work can take seconds (model calls), so it runs in the background; the page polls."""
    def work():
        with busy:
            try:
                fn(*args)
            except Exception as e:  # surface in the activity feed
                store.log(None, "code", "error", {"error": str(e)})
    threading.Thread(target=work, daemon=True).start()


# ------------------------------------------------------------------ helpers for display

def cg_name(cid):
    return store.ref["caregivers_by_id"].get(cid, {}).get("name", cid or "-")


def shift_label(sid):
    s = store.shift(sid) if sid else None
    if not s:
        return "-"
    d = date.fromisoformat(s["date"])
    return f"{d:%a %d %b} {s['start']}-{s['end']} · {store.ref['clients_by_id'][s['client_id']]['name']}"


def describe(e: dict) -> str:
    d = e.get("detail") if isinstance(e.get("detail"), dict) else {}
    args, res = d.get("args", {}), d.get("result")
    k = e["kind"]
    if k == "new_text":
        return f"📩 {cg_name(d.get('caregiver_id'))}: “{d.get('text')}”"
    if k == "reply":
        return f"💬 {cg_name(d.get('caregiver_id'))} replied: “{d.get('text')}”"
    if k == "find_my_shifts":
        return "🔎 Looked up the caregiver's upcoming shifts"
    if k == "open_shift":
        return f"📂 Opened shift {shift_label(args.get('shift_id'))}" if isinstance(res, dict) and "opened" in res \
            else f"⛔ open_shift refused: {res.get('refused') if isinstance(res, dict) else res}"
    if k == "list_candidates":
        n = len(res.get("candidates", [])) if isinstance(res, dict) else "?"
        return f"📋 Listed {n} caregivers who pass the hard rules"
    if k == "send_offer":
        if isinstance(res, dict) and res.get("refused"):
            return f"⛔ Offer to {cg_name(args.get('caregiver_id'))} blocked: {res['refused']}"
        return f"📤 Offer to {cg_name(args.get('caregiver_id'))}: “{args.get('text')}”" + (
            "" if isinstance(res, dict) else f" ({res})")
    if k == "send_message":
        return f"✉️ To {cg_name(args.get('caregiver_id'))}: “{args.get('text')}”"
    if k == "record_reply":
        return f"🧠 Read {cg_name(args.get('caregiver_id'))}'s reply as: {args.get('decision')}" + (
            f" (refused: {res['refused']})" if isinstance(res, dict) and res.get("refused") else "")
    if k == "assign":
        return f"✅ Assign {cg_name(args.get('caregiver_id'))}: {res if isinstance(res, str) else res.get('refused', res)}"
    if k == "wait":
        return f"⏳ {res}"
    if k == "escalate":
        return None  # the "escalated" event right after says the same thing
    if k == "escalated":
        return f"🙋 Handed to a human: {d.get('reason') or args.get('reason')}"
    if k == "filled":
        return f"🎉 Shift filled by {cg_name(d.get('caregiver_id'))}"
    if k == "blocked":
        return f"🛡️ Guardrail stopped {d.get('tool')}: {d.get('why')}"
    if k == "thought":
        return "💭 " + str(e["detail"]).replace("**", "").replace("__", "")
    if k.endswith("_approved") or k.endswith("_rejected"):
        return f"👤 Coordinator {k.replace('_', ' ')} for {cg_name(d.get('caregiver_id'))}" + (
            f": {d['note']}" if d.get("note") else "")
    if k == "offer_expired":
        return f"⌛ Offer to {cg_name(d.get('caregiver_id'))} expired (no reply in 60 min)"
    if k == "error":
        return f"⚠️ Error: {d.get('error')}"
    return f"{k}: {json.dumps(d)[:160]}"


def view_event(e):
    return {"id": e["id"], "ts": e["ts"], "job_id": e["job_id"], "actor": e["actor"], "kind": e["kind"],
            "text": describe(e)}


def visible(events):
    return [view_event(e) for e in events if describe(e) is not None]


def _llm_ready() -> bool:
    from .llm import PRESETS
    key_env = PRESETS.get(os.getenv("LLM_PROVIDER", "groq"), PRESETS["groq"])[2]
    return key_env is None or bool(os.getenv(key_env))


def state() -> dict:
    jobs = store.jobs()
    for j in jobs:
        j["caregiver"] = cg_name(j["caregiver_id"])
        j["shift"] = shift_label(j["shift_id"])
    aps = []
    for a in store.approvals():
        p = a["payload"]
        aps.append({"id": a["id"], "job_id": a["job_id"], "kind": a["kind"], "caregiver": cg_name(p["caregiver_id"]),
                    "caregiver_id": p["caregiver_id"], "text": p.get("text"), "shift": shift_label(p["shift_id"])})
    return {
        "clock": store.now_s(), "clock_label": f"{store.now():%a %d %b %Y, %H:%M}",
        "mode": store.meta("mode"), "modes": MODES, "engine": store.meta("engine"),
        "clock_speed": store.meta("clock_speed"), "clock_speeds": CLOCK_SPEEDS,
        "simulate_caregivers": store.meta("simulate_caregivers") == "1",
        "llm_ready": _llm_ready(),
        "busy": busy.locked(), "jobs": jobs, "approvals": aps,
        "events": visible(store.events()[-60:])[::-1],
    }


# ------------------------------------------------------------------ pages

@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {"s": state()})


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(request: Request, job_id: int):
    return templates.TemplateResponse(request, "job.html", {"job_id": job_id})


@app.get("/phone", response_class=HTMLResponse)
def phone(request: Request):
    now = store.now()
    counts = {}
    for sh in store.world()["shifts"]:
        if sh["caregiver_id"] and datetime.fromisoformat(f"{sh['date']}T{sh['start']}") > now:
            counts[sh["caregiver_id"]] = counts.get(sh["caregiver_id"], 0) + 1
    cgs = sorted([{"id": c["id"], "name": c["name"], "n": counts.get(c["id"], 0)} for c in store.ref["caregivers"]],
                 key=lambda c: (-c["n"], c["id"]))
    return templates.TemplateResponse(request, "phone.html", {"caregivers": cgs})


# ------------------------------------------------------------------ API

class SMS(BaseModel):
    caregiver_id: str = Field(examples=["CG05"])
    text: str = Field(examples=["sorry I'm sick, can't make tomorrow morning"])


class Decision(BaseModel):
    approve: bool
    note: str = ""


class Settings(BaseModel):
    clock_speed: str | None = None
    mode: str | None = None
    engine: str | None = None
    simulate_caregivers: bool | None = None


class Clock(BaseModel):
    minutes: float = 15


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/state")
def api_state():
    return state()


@app.post("/api/sms/inbound", status_code=202)
def api_inbound(sms: SMS, request: Request):
    """A caregiver texts the agency: a new cancellation, or a reply to an offer."""
    if sms.caregiver_id not in store.ref["caregivers_by_id"]:
        raise HTTPException(404, "unknown caregiver")
    if not sms.text.strip():
        raise HTTPException(422, "empty text")
    if store.meta("engine") == "llm" and not state()["llm_ready"]:
        raise HTTPException(400, "LLM engine selected but the API key is not set (see .env.example)")
    rate_limit(request)
    if store.meta("engine") == "llm" and not llm_budget_left():
        raise HTTPException(429, "Today's AI budget for this demo is used up. Switch the engine to Rules or try tomorrow.")
    run_bg(service.inbound_sms, sms.caregiver_id, sms.text.strip()[:500])
    return {"accepted": True}


@app.post("/api/approvals/{approval_id}", status_code=202)
def api_decide(approval_id: int, d: Decision):
    a = store.approval(approval_id)
    if not a:
        raise HTTPException(404, "no such approval")
    if a["status"] != "pending":
        raise HTTPException(409, f"already {a['status']}")
    run_bg(service.decide, approval_id, d.approve, "coordinator", d.note)
    return {"accepted": True}


@app.post("/api/clock/advance", status_code=202)
def api_advance(c: Clock):
    """Move the demo clock forward; simulated replies and timeouts happen along the way."""
    if not 0 < c.minutes <= 24 * 60:
        raise HTTPException(422, "minutes must be between 0 and 1440")
    run_bg(service.tick, c.minutes)
    return {"accepted": True}


@app.post("/api/settings")
def api_settings(s: Settings):
    if s.clock_speed is not None:
        if s.clock_speed not in CLOCK_SPEEDS:
            raise HTTPException(422, "unknown clock speed")
        store.set_meta("clock_speed", s.clock_speed)
    if s.mode:
        if s.mode not in MODES:
            raise HTTPException(422, "unknown mode")
        store.set_meta("mode", s.mode)
    if s.engine:
        if s.engine not in ("rules", "llm"):
            raise HTTPException(422, "engine must be rules or llm")
        store.set_meta("engine", s.engine)
    if s.simulate_caregivers is not None:
        store.set_meta("simulate_caregivers", "1" if s.simulate_caregivers else "0")
        service.sim = sim if s.simulate_caregivers else None
    return state()


@app.post("/api/reset")
def api_reset(x_admin_token: str = Header(default="")):
    if ADMIN_TOKEN and x_admin_token != ADMIN_TOKEN:
        raise HTTPException(403, "Only the demo admin can reset everything.")
    with busy:
        speed = store.meta("clock_speed")
        store.reset()
        store.set_meta("clock_speed", speed or "10")
        seed_notes()
        sim.pending.clear()
        sim.plans.clear()
        sim.truth.clear()
        service.sim = sim
        service.save_sim()
    return state()


@app.get("/api/stats")
def api_stats():
    """Usage numbers for the user-testing report."""
    db = store.db
    one = lambda q: db.execute(q).fetchone()[0]
    jobs = store.jobs()
    return {
        "jobs": len(jobs),
        "filled": sum(j["status"] == "filled" for j in jobs),
        "handed_to_human": sum(j["status"] == "needs_human" for j in jobs),
        "in_progress": sum(j["status"] in ("running", "waiting", "approval") for j in jobs),
        "texts_from_caregivers": one("SELECT COUNT(*) FROM messages WHERE direction='in'"),
        "texts_sent_by_agent": one("SELECT COUNT(*) FROM messages WHERE direction='out'"),
        "offers": one("SELECT COUNT(*) FROM offers"),
        "approvals_approved": one("SELECT COUNT(*) FROM approvals WHERE status='approved'"),
        "approvals_rejected": one("SELECT COUNT(*) FROM approvals WHERE status='rejected' AND decided_by!='system'"),
        "guardrail_blocks": one("SELECT COUNT(*) FROM events WHERE actor='guardrail'"),
        "wrong_shift_reports": one("SELECT COUNT(*) FROM events WHERE kind='escalated' AND detail LIKE '%wrong shift%'"),
        "errors": one("SELECT COUNT(*) FROM events WHERE kind='error'"),
        "model_calls": service.usage.calls,
    }


@app.get("/api/jobs/{job_id}")
def api_job(job_id: int):
    try:
        j = store.job(job_id)
    except TypeError:
        raise HTTPException(404, "no such job")
    j.pop("conversation", None)
    j["caregiver"] = cg_name(j["caregiver_id"])
    j["shift"] = shift_label(j["shift_id"])
    offers = store.offers(job_id)
    for o in offers:
        o["caregiver"] = cg_name(o["caregiver_id"])
    msgs = store.messages(job_id=job_id)
    for m in msgs:
        m["caregiver"] = cg_name(m["caregiver_id"])
    return {"job": j, "offers": offers, "messages": msgs,
            "approvals": store.approvals(status=None, job_id=job_id),
            "events": visible(store.events(job_id))}


@app.get("/api/caregivers/{caregiver_id}")
def api_caregiver(caregiver_id: str):
    cg = store.ref["caregivers_by_id"].get(caregiver_id)
    if not cg:
        raise HTTPException(404, "unknown caregiver")
    now = store.now()
    upcoming = sorted([s for s in store.world()["shifts"] if s["caregiver_id"] == caregiver_id
                       and datetime.fromisoformat(f"{s['date']}T{s['start']}") > now],
                      key=lambda s: (s["date"], s["start"]))
    return {"caregiver": {"id": cg["id"], "name": cg["name"]}, "clock": store.now_s(),
            "upcoming_shifts": [shift_label(s["id"]) for s in upcoming],
            "messages": store.messages(caregiver_id=caregiver_id)}
