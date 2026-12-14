"""ShiftFill web app: coordinator dashboard, caregiver phone, JSON API.

uvicorn shiftfill.web:app --reload        then open http://127.0.0.1:8000
API docs at /docs (for automated testers).
"""
from __future__ import annotations

import json
import os
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

import time
from collections import defaultdict, deque

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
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
    carry = 0.0  # the clock stores whole minutes, so keep the leftover fraction between ticks
    while True:
        time.sleep(TICK_SECONDS)
        speed = float(store.meta("clock_speed") or 0)
        if speed <= 0:
            continue
        carry += TICK_SECONDS * speed / 60
        whole = int(carry)
        if whole < 1 or not busy.acquire(blocking=False):
            continue
        carry -= whole
        try:
            service.tick(minutes=whole)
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
app.mount("/static", StaticFiles(directory=str(ROOT / "shiftfill" / "static")), name="static")


def seed_notes() -> None:
    for f in ["cases_dev.json", "cases_test.json"]:
        for c in json.loads((ROOT / "data" / f).read_text()):
            if c["notes"]:
                sh = store.shift(c["gold"]["shift_id"])
                store.set_notes(sh["client_id"], c["notes"])


_fresh = not store.db.execute("SELECT 1 FROM client_notes LIMIT 1").fetchone()
if _fresh:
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
    if k == "claimed":
        return f"🗺️ {cg_name(d.get('caregiver_id'))} took {shift_label(d.get('shift_id'))} from the map"
    if k == "visit_requested":
        return f"➕ Family of {store.ref['clients_by_id'].get(d.get('client_id'), {}).get('name', '?')} asked for a visit: {shift_label(d.get('shift_id'))}"
    if k == "visit_cancelled":
        return f"➖ Family cancelled {shift_label(d.get('shift_id'))}"
    if k in ("went_online", "went_offline"):
        return f"{'🟢' if k == 'went_online' else '⚪'} {cg_name(d.get('caregiver_id'))} went {'online' if k == 'went_online' else 'offline'}"
    if k == "notes_updated":
        return f"📝 Family updated preferences for {store.ref['clients_by_id'].get(d.get('client_id'), {}).get('name', '?')}"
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
def landing(request: Request):
    return templates.TemplateResponse(request, "landing.html", {})


@app.get("/coordinator", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse(request, "dashboard.html", {"s": state()})


@app.get("/family", response_class=HTMLResponse)
def family_page(request: Request):
    clients = [{"id": c["id"], "name": c["name"]} for c in store.ref["clients"]]
    return templates.TemplateResponse(request, "family.html", {"clients": clients})


@app.get("/caregiver", response_class=HTMLResponse)
def caregiver_page(request: Request):
    cgs = [{"id": c["id"], "name": c["name"]} for c in store.ref["caregivers"]]
    return templates.TemplateResponse(request, "caregiver.html", {"caregivers": cgs})


@app.get("/phone")
def phone_redirect():
    return RedirectResponse("/caregiver")


@app.get("/jobs/{job_id}", response_class=HTMLResponse)
def job_page(request: Request, job_id: int):
    return templates.TemplateResponse(request, "job.html", {"job_id": job_id})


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


# ------------------------------------------------------------------ family and caregiver apps

def visit_status(sh: dict) -> dict:
    """How a visit looks to the family, in plain words."""
    job = store.job_for_shift(sh["id"])
    st = sh["status"]
    if st == "cancelled":
        return {"key": "cancelled", "label": "Cancelled"}
    if st == "needs_human":
        return {"key": "attention", "label": "The agency is arranging cover"}
    if st == "open":
        if job and job["status"] == "approval":
            return {"key": "confirming", "label": "Replacement found, confirming"}
        offers = len(store.offers(job["id"])) if job else 0
        return {"key": "finding", "label": "Finding a caregiver" + (f" ({offers} asked so far)" if offers else "")}
    if st == "filled" and job and job["caregiver_id"]:
        return {"key": "replaced", "label": f"Covered by {cg_name(sh['caregiver_id'])}"}
    if st == "filled":
        return {"key": "confirmed", "label": f"Confirmed with {cg_name(sh['caregiver_id'])}"}
    return {"key": "confirmed", "label": f"Confirmed with {cg_name(sh['caregiver_id'])}"}


def area_point(sh: dict) -> tuple[float, float]:
    """Approximate location for caregivers who aren't confirmed: about half a mile off, stable per visit."""
    import hashlib
    c = store.ref["clients_by_id"][sh["client_id"]]
    h = hashlib.sha256(sh["client_id"].encode()).digest()
    return (round(c["lat"] + (h[0] / 255 - 0.5) * 0.014, 4), round(c["lon"] + (h[1] / 255 - 0.5) * 0.016, 4))


def _client(client_id: str) -> dict:
    c = store.ref["clients_by_id"].get(client_id)
    if not c:
        raise HTTPException(404, "unknown client")
    return c


class VisitRequest(BaseModel):
    date: str = Field(examples=["2027-01-13"])
    start: str = Field(examples=["13:00"])
    note: str = ""


class Notes(BaseModel):
    notes: str = Field(max_length=600)


class Online(BaseModel):
    online: bool


class Reply(BaseModel):
    accept: bool | None = None
    text: str = ""


class AppCancel(BaseModel):
    reason: str = Field("", max_length=200)


def _act(fn, *args):
    """Run an app action now (it changes data the page shows next); turn rule refusals into 409s."""
    with busy:
        try:
            return fn(*args)
        except ValueError as e:
            raise HTTPException(409, str(e))


@app.get("/api/family/clients")
def api_family_clients():
    return [{"id": c["id"], "name": c["name"]} for c in store.ref["clients"]]


@app.get("/api/family/{client_id}")
def api_family(client_id: str):
    c = _client(client_id)
    now = store.now()
    visits = []
    for sh in sorted(store.world()["shifts"], key=lambda x: (x["date"], x["start"])):
        if sh["client_id"] != client_id:
            continue
        end = datetime.fromisoformat(f"{sh['date']}T{sh['end']}")
        if end < now:
            continue
        d = date.fromisoformat(sh["date"])
        visits.append({"id": sh["id"], "date": sh["date"], "day": f"{d:%A}", "day_short": f"{d:%a %d %b}",
                       "start": sh["start"], "end": sh["end"], "caregiver": cg_name(sh["caregiver_id"])
                       if sh["caregiver_id"] else None, "status": visit_status(sh)})
    return {"client": {"id": c["id"], "name": c["name"], "needs": c["needs"]}, "clock": store.now_s(),
            "clock_label": f"{now:%A %d %b, %H:%M}", "notes": store.notes(client_id), "visits": visits,
            "week": [(date.fromisoformat(store.ref["week_start"]) + timedelta(days=i)).isoformat() for i in range(7)]}


@app.post("/api/family/{client_id}/visits")
def api_family_request(client_id: str, v: VisitRequest, request: Request):
    _client(client_id)
    rate_limit(request)
    if store.meta("engine") == "llm" and not llm_budget_left():
        raise HTTPException(429, "Today's AI budget for this demo is used up.")
    sid, _ = _act(service.family_request, client_id, v.date, v.start, v.note.strip()[:300])
    return {"shift_id": sid}


@app.post("/api/family/{client_id}/visits/{shift_id}/cancel")
def api_family_cancel(client_id: str, shift_id: str):
    _act(service.family_cancel, shift_id, client_id)
    return {"cancelled": shift_id}


@app.post("/api/family/{client_id}/notes")
def api_family_notes(client_id: str, n: Notes):
    _client(client_id)
    store.set_notes(client_id, n.notes.strip())
    store.log(None, "family", "notes_updated", {"client_id": client_id})
    return {"saved": True}


@app.get("/api/caregiver/{caregiver_id}/app")
def api_caregiver_app(caregiver_id: str):
    cg = store.ref["caregivers_by_id"].get(caregiver_id)
    if not cg:
        raise HTTPException(404, "unknown caregiver")
    from . import rules as R
    now = store.now()
    view = store.world()
    online = caregiver_id in store.online_ids()
    mine, nearby = [], []
    for sh in sorted(view["shifts"], key=lambda x: (x["date"], x["start"])):
        start = datetime.fromisoformat(f"{sh['date']}T{sh['start']}")
        if start <= now:
            continue
        d = date.fromisoformat(sh["date"])
        base = {"id": sh["id"], "day_short": f"{d:%a %d %b}", "start": sh["start"], "end": sh["end"],
                "hours_away": round((start - now).total_seconds() / 3600, 1)}
        if sh["caregiver_id"] == caregiver_id:
            c = store.ref["clients_by_id"][sh["client_id"]]
            mine.append({**base, "client": c["name"], "lat": c["lat"], "lon": c["lon"],
                         "miles": round(R.miles(cg, c), 1)})
        elif sh["status"] in ("open", "needs_human") and not sh["caregiver_id"]:
            c = store.ref["clients_by_id"][sh["client_id"]]
            dist = R.miles(cg, c)
            if dist > R.MAX_DISTANCE_MILES:
                continue
            job = store.job_for_shift(sh["id"])
            why = R.check(view, sh, cg)
            if job and job["caregiver_id"] == caregiver_id:
                why = why + ["you cancelled this visit"]
            lat, lon = area_point(sh)
            nearby.append({**base, "miles": round(dist, 1), "lat": lat, "lon": lon, "needs": c["needs"],
                           "urgent": (start - now) < timedelta(hours=12), "eligible": not why,
                           "why_not": "; ".join(why), "confirming": bool(job and job["status"] == "approval")})
    offers = []
    for o in store.db.execute("SELECT * FROM offers WHERE caregiver_id=? AND status='sent' ORDER BY id DESC",
                              (caregiver_id,)):
        o = dict(o)
        sh = store.shift(o["shift_id"])
        job = store.job(o["job_id"])
        if job["status"] in ("filled", "needs_human", "closed"):
            continue
        d = date.fromisoformat(sh["date"])
        offers.append({"shift_id": sh["id"], "day_short": f"{d:%a %d %b}", "start": sh["start"], "end": sh["end"],
                       "text": o["text"], "miles": round(R.miles(cg, store.ref["clients_by_id"][sh["client_id"]]), 1)})
    return {"caregiver": {"id": cg["id"], "name": cg["name"], "lat": cg["lat"], "lon": cg["lon"],
                          "skills": cg["skills"], "languages": cg["languages"]},
            "online": online, "clock": store.now_s(), "clock_label": f"{now:%A %d %b, %H:%M}",
            "mine": mine, "nearby": nearby, "offers": offers,
            "messages": store.messages(caregiver_id=caregiver_id)[-30:]}


@app.post("/api/caregiver/{caregiver_id}/online")
def api_caregiver_online(caregiver_id: str, o: Online):
    if caregiver_id not in store.ref["caregivers_by_id"]:
        raise HTTPException(404, "unknown caregiver")
    store.set_online(caregiver_id, o.online)
    store.log(None, "caregiver", "went_online" if o.online else "went_offline", {"caregiver_id": caregiver_id})
    return {"online": o.online}


@app.post("/api/caregiver/{caregiver_id}/claim/{shift_id}")
def api_caregiver_claim(caregiver_id: str, shift_id: str):
    if caregiver_id not in store.ref["caregivers_by_id"]:
        raise HTTPException(404, "unknown caregiver")
    if caregiver_id not in store.online_ids():
        raise HTTPException(409, "Go online to take visits.")
    return {"result": _act(service.claim, caregiver_id, shift_id)}


@app.post("/api/caregiver/{caregiver_id}/reply", status_code=202)
def api_caregiver_reply(caregiver_id: str, r: Reply, request: Request):
    if caregiver_id not in store.ref["caregivers_by_id"]:
        raise HTTPException(404, "unknown caregiver")
    rate_limit(request)
    if not store.active_job_for_offer(caregiver_id):
        raise HTTPException(409, "No open offer for you right now.")
    run_bg(service.respond_offer, caregiver_id, bool(r.accept), r.text.strip()[:300])
    return {"accepted": True}


@app.post("/api/caregiver/{caregiver_id}/visits/{shift_id}/cancel", status_code=202)
def api_caregiver_cancel(caregiver_id: str, shift_id: str, c: AppCancel, request: Request):
    sh = store.shift(shift_id)
    if not sh or sh["caregiver_id"] != caregiver_id:
        raise HTTPException(409, "That visit is not yours.")
    rate_limit(request)
    if store.meta("engine") == "llm" and not llm_budget_left():
        raise HTTPException(429, "Today's AI budget for this demo is used up.")
    run_bg(service.app_cancel, caregiver_id, shift_id, c.reason.strip())
    return {"accepted": True}


def seed_demo() -> None:
    """A few caregivers have already cancelled, so the map has visits that need someone."""
    now = store.now()
    picks, used = [], set()
    for sh in sorted(store.world()["shifts"], key=lambda x: (x["date"], x["start"])):
        start = datetime.fromisoformat(f"{sh['date']}T{sh['start']}")
        if start < now + timedelta(hours=5) or sh["caregiver_id"] in used or sh["client_id"] in used \
                or sh["date"] in used:
            continue
        picks.append(sh)
        used.update([sh["caregiver_id"], sh["client_id"], sh["date"]])
        if len(picks) == 4:
            break
    reasons = ["my car broke down", "running a fever", "family emergency", "my son is sick"]
    for sh, why in zip(picks, reasons):
        try:
            service.app_cancel(sh["caregiver_id"], sh["id"], why)
        except Exception as e:  # never block startup
            store.log(None, "code", "error", {"error": f"seed: {e}"})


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
    if os.getenv("SHIFTFILL_SEED", "1") == "1":
        run_bg(seed_demo)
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


# A fresh database starts with a few cancelled visits, so the map and dashboards have something going on.
if _fresh and os.getenv("SHIFTFILL_SEED", "1") == "1":
    run_bg(seed_demo)
