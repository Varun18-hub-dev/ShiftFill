"""ShiftFill live pilot: real people as families and caregivers, in real time.

uvicorn shiftfill.liveweb:app        then open http://127.0.0.1:8000

Sign-in is a cookie set when someone joins (no passwords; it's a pilot). Everything people do is
recorded in the events table; /pilot shows numbers and, with the admin token, the full log and a CSV.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import queue
import threading
import time
from collections import defaultdict, deque
from datetime import date, datetime, timedelta
from pathlib import Path

from fastapi import Cookie, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from . import rules as R
from .live import SKILLS, LiveStore, skill_label
from .llm import ChatModel, PRESETS
from .service import Service

ROOT = Path(__file__).resolve().parents[1]
DB = os.getenv("SHIFTFILL_DB", str(ROOT / "data" / "live.db"))
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
FEEDBACK_URL = os.getenv("FEEDBACK_URL", "")
MAX_LLM_CALLS_PER_DAY = int(os.getenv("MAX_LLM_CALLS_PER_DAY", "1500"))
ACTIONS_PER_HOUR_PER_IP = int(os.getenv("ACTIONS_PER_HOUR_PER_IP", "120"))
NEARBY_KM = float(os.getenv("NEARBY_KM", "25"))
COOKIE = "sf_live"

store = LiveStore(DB)
if os.getenv("DEFAULT_ENGINE") and not store.meta("engine_set_by_env"):
    store.set_meta("engine", os.getenv("DEFAULT_ENGINE"))
    store.set_meta("engine_set_by_env", "1")
_model = None


def model_factory():
    global _model
    if _model is None:
        _model = ChatModel(os.getenv("LLM_PROVIDER", "groq"))
    return _model


def llm_ready() -> bool:
    key_env = PRESETS.get(os.getenv("LLM_PROVIDER", "groq"), PRESETS["groq"])[2]
    return key_env is None or bool(os.getenv(key_env))


service = Service(store, model_factory=model_factory, simulator=None)
service.deadline_min = 0       # real people: keep trying until the visit starts
service.offer_cutoff_min = 0
busy = threading.RLock()       # held briefly for every change people make, and by each agent tool call
service.tool_lock = busy
AGENT_WORKERS = int(os.getenv("AGENT_WORKERS", "3"))
agent_queue: "queue.Queue" = queue.Queue()
templates = Jinja2Templates(directory=str(ROOT / "shiftfill" / "templates"))
templates.env.globals["feedback_url"] = FEEDBACK_URL
app = FastAPI(title="ShiftFill live pilot", description="Real families and caregivers, matched in real time.")
app.mount("/static", StaticFiles(directory=str(ROOT / "shiftfill" / "static")), name="static")
_hits: dict[str, deque] = defaultdict(deque)


def engine() -> str:
    e = store.meta("engine", "rules")
    if e == "llm" and (not llm_ready() or not llm_budget_left()):
        return "rules"  # never leave real people waiting because the AI is unavailable
    return e


def llm_budget_left() -> bool:
    day = time.strftime("%Y-%m-%d")
    if store.meta("llm_day") != day:
        store.set_meta("llm_day", day)
        store.set_meta("llm_calls_base", str(service.usage.calls))
    return service.usage.calls - int(store.meta("llm_calls_base") or 0) < MAX_LLM_CALLS_PER_DAY


def rate_limit(request: Request) -> None:
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0]
    q, now = _hits[ip], time.time()
    while q and now - q[0] > 3600:
        q.popleft()
    if len(q) >= ACTIONS_PER_HOUR_PER_IP:
        raise HTTPException(429, "Too many actions from you this hour. Please wait a bit.")
    q.append(now)


def me(token: str | None, role: str | None = None) -> dict:
    p = store.by_token(token or "")
    if not p:
        raise HTTPException(401, "Please join first.")
    if role and p["role"] != role:
        raise HTTPException(403, f"This is for {role}s.")
    return p


def act(fn, *args):
    with busy:
        try:
            return fn(*args)
        except ValueError as e:
            raise HTTPException(409, str(e))


def run_bg(fn, *args) -> None:
    """Agent work goes to a small pool of workers, so people's taps never wait for the AI to think."""
    agent_queue.put((fn, args))


def _worker() -> None:
    while True:
        fn, args = agent_queue.get()
        try:
            fn(*args)
        except Exception as e:
            store.log(None, "code", "error", {"error": str(e)})
        finally:
            agent_queue.task_done()


for _ in range(AGENT_WORKERS):
    threading.Thread(target=_worker, daemon=True).start()


def _ticker() -> None:
    """Every 20 seconds: wake agents whose wait is over, expire silent offers, close visits that started."""
    while True:
        time.sleep(20)
        if agent_queue.unfinished_tasks == 0:
            run_bg(service.tick, 0)


if os.getenv("SHIFTFILL_TICKER", "1") == "1":
    threading.Thread(target=_ticker, daemon=True).start()


# ------------------------------------------------------------------ helpers

def km(a: dict, b: dict) -> float:
    return round(R.miles(a, b) * 1.609, 1)


def blur(pid_or_sid: str, lat: float, lon: float, metres: int = 400) -> tuple[float, float]:
    """A stable point a few hundred metres away, so others see the area but not the house."""
    h = hashlib.sha256(pid_or_sid.encode()).digest()
    d = metres / 111_000
    return round(lat + (h[0] / 255 - 0.5) * 2 * d, 4), round(lon + (h[1] / 255 - 0.5) * 2 * d, 4)


def start_of(sh: dict) -> datetime:
    return datetime.fromisoformat(f"{sh['date']}T{sh['start']}")


def end_of(sh: dict) -> datetime:
    e = datetime.fromisoformat(f"{sh['date']}T{sh['end']}")
    return e + timedelta(days=1) if e <= start_of(sh) else e  # overnight visit


def when(sh: dict) -> str:
    d = date.fromisoformat(sh["date"])
    today = store.now().date()
    day = "Today" if d == today else "Tomorrow" if d == today + timedelta(days=1) else f"{d:%a %d %b}"
    overnight = sh["end"] <= sh["start"]
    return f"{day}, {sh['start']}–{sh['end']}" + (" (next day)" if overnight else "")


def name_of(pid: str | None) -> str:
    p = store.person(pid) if pid else None
    return p["name"] if p else "someone"


def online_caregivers() -> list[dict]:
    ids = store.online_ids()
    return [c for c in store.ref["caregivers"] if c["id"] in ids]


def family_status(sh: dict) -> dict:
    now = store.now()
    job = store.job_for_shift(sh["id"])
    if sh["status"] == "cancelled":
        return {"key": "cancelled", "label": "Cancelled"}
    if sh["caregiver_id"] and sh["status"] == "filled":
        if end_of(sh) <= now:
            return {"key": "closed", "label": f"Done, with {name_of(sh['caregiver_id'])}"}
        return {"key": "confirmed", "label": f"{name_of(sh['caregiver_id'])} is coming"}
    if start_of(sh) <= now:
        return {"key": "attention", "label": "No one accepted in time"}
    asked = len(store.offers(job["id"])) if job else 0
    if sh["status"] == "needs_human":
        return {"key": "finding", "label": "Waiting for a caregiver to come online"}
    return {"key": "finding", "label": "Looking for a caregiver" + (f": {asked} asked so far" if asked else "")}


# ------------------------------------------------------------------ pages

@app.get("/", response_class=HTMLResponse)
def landing(request: Request, sf_live: str | None = Cookie(None)):
    if store.by_token(sf_live or ""):
        return RedirectResponse("/app")
    return templates.TemplateResponse(request, "live_landing.html", {})


@app.get("/join", response_class=HTMLResponse)
def join_page(request: Request, role: str = "family"):
    if role not in ("family", "caregiver"):
        role = "family"
    return templates.TemplateResponse(request, "live_join.html", {"role": role, "skills": SKILLS})


@app.get("/app", response_class=HTMLResponse)
def app_page(request: Request, sf_live: str | None = Cookie(None)):
    p = store.by_token(sf_live or "")
    if not p:
        return RedirectResponse("/")
    tpl = "live_family.html" if p["role"] == "family" else "live_caregiver.html"
    return templates.TemplateResponse(request, tpl, {"me": p, "skills": SKILLS})


@app.get("/pilot", response_class=HTMLResponse)
def pilot_page(request: Request):
    return templates.TemplateResponse(request, "live_pilot.html", {})


@app.get("/privacy", response_class=HTMLResponse)
def privacy_page(request: Request):
    return templates.TemplateResponse(request, "live_privacy.html", {})


@app.get("/healthz")
def healthz():
    return {"ok": True}


# ------------------------------------------------------------------ joining and account

class Join(BaseModel):
    role: str
    name: str = Field(max_length=60)
    lat: float
    lon: float
    skills: list[str] = []
    consent: bool


class Where(BaseModel):
    lat: float
    lon: float


class Skills(BaseModel):
    skills: list[str]


@app.post("/api/join")
def api_join(j: Join, request: Request, response: Response):
    rate_limit(request)
    if not j.consent:
        raise HTTPException(422, "Please agree to the pilot terms to join.")
    try:
        p = store.join(j.role, j.name, j.lat, j.lon, j.skills, request.headers.get("user-agent", ""))
    except ValueError as e:
        raise HTTPException(422, str(e))
    response.set_cookie(COOKIE, p["token"], max_age=60 * 60 * 24 * 60, httponly=True, samesite="lax",
                        secure=request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https")
    return {"id": p["id"], "role": p["role"], "name": p["name"]}


@app.get("/api/me")
def api_me(sf_live: str | None = Cookie(None)):
    p = me(sf_live)
    return {"id": p["id"], "role": p["role"], "name": p["name"], "lat": p["lat"], "lon": p["lon"],
            "skills": json.loads(p["skills"] or "[]")}


@app.post("/api/me/location")
def api_move(w: Where, sf_live: str | None = Cookie(None)):
    p = me(sf_live)
    store.move(p["id"], w.lat, w.lon)
    return {"ok": True}


@app.post("/api/me/skills")
def api_skills(s: Skills, sf_live: str | None = Cookie(None)):
    p = me(sf_live, "caregiver")
    store.set_skills(p["id"], s.skills)
    store.log(None, "caregiver", "skills_updated", {"person_id": p["id"], "skills": s.skills})
    return {"ok": True}


@app.post("/api/me/signout")
def api_signout(response: Response):
    response.delete_cookie(COOKIE)
    return {"ok": True}


@app.post("/api/me/delete")
def api_delete(response: Response, sf_live: str | None = Cookie(None)):
    p = me(sf_live)
    with busy:
        if p["role"] == "caregiver":
            store.set_online(p["id"], False)
        store.forget(p["id"])
    response.delete_cookie(COOKIE)
    return {"deleted": True}


# ------------------------------------------------------------------ family

class CareRequest(BaseModel):
    start: str = Field(examples=["2026-12-15T17:00"])
    hours: float = Field(2, ge=1, le=12)
    needs: list[str] = []
    other: str = Field("", max_length=80)   # help needed that isn't in the list, typed by the family
    note: str = Field("", max_length=300)


@app.get("/api/f")
def api_family(sf_live: str | None = Cookie(None)):
    p = me(sf_live, "family")
    now = store.now()
    visits = []
    for sh in sorted(store.world()["shifts"], key=lambda x: (x["date"], x["start"]), reverse=True):
        if sh["client_id"] != p["id"]:
            continue
        info = store.request_info(sh["id"])
        v = {"id": sh["id"], "when": when(sh), "start": f"{sh['date']}T{sh['start']}", "status": family_status(sh),
             "needs": [SKILLS[n] for n in info["needs"]], "note": info["note"],
             "upcoming": end_of(sh) > now and sh["status"] != "cancelled"}
        if sh["caregiver_id"] and sh["status"] == "filled":
            cg = store.ref["caregivers_by_id"].get(sh["caregiver_id"])
            if cg:
                lat, lon = blur(cg["id"], cg["lat"], cg["lon"])
                v["caregiver"] = {"name": cg["name"], "lat": lat, "lon": lon, "km": km(cg, p)}
        visits.append(v)
    near = []
    for c in online_caregivers():
        d = km(c, p)
        if d <= NEARBY_KM:
            lat, lon = blur(c["id"], c["lat"], c["lon"], 600)
            near.append({"lat": lat, "lon": lon, "km": d})
    return {"me": {"name": p["name"], "lat": p["lat"], "lon": p["lon"]}, "now": now.isoformat(timespec="minutes"),
            "now_label": f"{now:%a %d %b, %H:%M}", "visits": visits, "caregivers_online": near,
            "skills": SKILLS}


@app.post("/api/f/requests")
def api_request(r: CareRequest, request: Request, sf_live: str | None = Cookie(None)):
    p = me(sf_live, "family")
    rate_limit(request)
    try:
        start = datetime.fromisoformat(r.start).replace(second=0, microsecond=0)
    except ValueError:
        raise HTTPException(422, "Pick a date and time.")
    now = store.now()
    if start < now + timedelta(minutes=15):
        raise HTTPException(422, "Ask for care at least 15 minutes ahead.")
    if start > now + timedelta(days=14):
        raise HTTPException(422, "You can ask up to 2 weeks ahead.")
    with busy:
        mine = [s for s in store.world()["shifts"] if s["client_id"] == p["id"] and s["status"] != "cancelled"
                and start_of(s) < start + timedelta(hours=r.hours) and end_of(s) > start]
        if mine:
            raise HTTPException(409, "You already have a visit at that time.")
        other = " ".join(r.other.split())
        note = (f"Also needs: {other}. " if other else "") + r.note.strip()
        sid = store.add_request(p["id"], start, r.hours, r.needs, note.strip())
        job = store.create_job(None, f"{p['name']} asked for care", engine())
        store.update_job(job, shift_id=sid)
        store.log(job, "family", "visit_requested", {"person_id": p["id"], "shift_id": sid, "start": r.start,
                                                     "hours": r.hours, "needs": r.needs})
    sh = store.shift(sid)
    n_online = len(online_caregivers())
    run_bg(service._run, job, (
        f"Now: {now:%A %d %b %Y %H:%M}. Autonomy mode: fully automatic; the first caregiver to accept gets it.\n"
        f"{p['name']} asked for a care visit: {when(sh)}. Needs: {', '.join(SKILLS[n] for n in r.needs) or 'none'}. "
        f"Note from the family: {r.note or '(none)'}. {n_online} caregivers are online right now. "
        f"The visit is already open. Get it covered: list_candidates, then send offers. Distances are in km."))
    return {"id": sid}


@app.post("/api/f/requests/{sid}/cancel")
def api_family_cancel(sid: str, sf_live: str | None = Cookie(None)):
    p = me(sf_live, "family")
    act(service.family_cancel, sid, p["id"])
    return {"cancelled": sid}


# ------------------------------------------------------------------ caregiver

class Online(BaseModel):
    online: bool


class Reason(BaseModel):
    reason: str = Field("", max_length=200)


@app.get("/api/c")
def api_caregiver(sf_live: str | None = Cookie(None)):
    p = me(sf_live, "caregiver")
    cg = store.ref["caregivers_by_id"][p["id"]]
    now = store.now()
    online = p["id"] in store.online_ids()
    view = store.world()
    hidden = store.hidden_for(p["id"])
    my_offers = {}
    for o in store.db.execute("SELECT * FROM offers WHERE caregiver_id=? AND status='sent'", (p["id"],)):
        my_offers[o["shift_id"]] = dict(o)
    nearby, mine = [], []
    for sh in sorted(view["shifts"], key=lambda x: (x["date"], x["start"])):
        fam = store.ref["clients_by_id"].get(sh["client_id"])
        if not fam:
            continue
        if sh["caregiver_id"] == p["id"] and sh["status"] == "filled" and end_of(sh) > now:
            mine.append({"id": sh["id"], "when": when(sh), "family": fam["name"], "lat": fam["lat"], "lon": fam["lon"],
                         "km": km(cg, fam), "needs": [SKILLS[n] for n in sh.get("needs") or []],
                         "note": store.request_info(sh["id"])["note"], "started": start_of(sh) <= now})
            continue
        if sh["status"] not in ("open", "needs_human") or sh["caregiver_id"] or start_of(sh) <= now:
            continue
        d = km(cg, fam)
        if sh["id"] in hidden or (d > NEARBY_KM and sh["id"] not in my_offers):
            continue  # beyond the map radius, unless the AI asked this caregiver directly
        why = R.check(view, sh, cg)
        if p["id"] in store.cancellers(sh["id"]):
            why.append("you cancelled this visit")
        lat, lon = blur(sh["id"], fam["lat"], fam["lon"])
        nearby.append({"id": sh["id"], "when": when(sh), "km": d, "lat": lat, "lon": lon,
                       "needs": [SKILLS[n] for n in sh.get("needs") or []], "note": store.request_info(sh["id"])["note"],
                       "hours_away": round((start_of(sh) - now).total_seconds() / 3600, 1),
                       "eligible": not why, "why_not": "; ".join(why), "offered": sh["id"] in my_offers,
                       "offer_text": my_offers.get(sh["id"], {}).get("text")})
    nearby.sort(key=lambda v: (not v["offered"], not v["eligible"], v["hours_away"]))
    my_skills = json.loads(p["skills"] or "[]")
    return {"me": {"name": p["name"], "lat": p["lat"], "lon": p["lon"], "skills": my_skills,
                   "other_skills": [skill_label(k) for k in my_skills if k.startswith("other:")]},
            "online": online, "now_label": f"{now:%a %d %b, %H:%M}", "nearby": nearby, "mine": mine,
            "skills": SKILLS}


@app.post("/api/c/online")
def api_online(o: Online, sf_live: str | None = Cookie(None)):
    p = me(sf_live, "caregiver")
    store.set_online(p["id"], o.online)
    store.log(None, "caregiver", "went_online" if o.online else "went_offline",
              {"person_id": p["id"], "caregiver_id": p["id"]})
    return {"online": o.online}


@app.post("/api/c/accept/{sid}")
def api_accept(sid: str, request: Request, sf_live: str | None = Cookie(None)):
    p = me(sf_live, "caregiver")
    rate_limit(request)
    if p["id"] not in store.online_ids():
        raise HTTPException(409, "Go online to take visits.")
    sh = store.shift(sid)
    if not sh or start_of(sh) <= store.now():
        raise HTTPException(409, "This visit has already started.")
    had_offer = bool(store.db.execute("SELECT 1 FROM offers WHERE caregiver_id=? AND shift_id=? AND status='sent'",
                                      (p["id"], sid)).fetchone())
    result = act(service.claim, p["id"], sid)
    store.log(None, "caregiver", "accepted", {"person_id": p["id"], "shift_id": sid,
                                              "via": "offer" if had_offer else "map"})
    return {"result": result}


@app.post("/api/c/decline/{sid}")
def api_decline(sid: str, request: Request, sf_live: str | None = Cookie(None)):
    p = me(sf_live, "caregiver")
    rate_limit(request)
    store.hide(p["id"], sid)
    offer = store.db.execute("SELECT job_id FROM offers WHERE caregiver_id=? AND shift_id=? AND status='sent'",
                             (p["id"], sid)).fetchone()
    store.log(offer["job_id"] if offer else None, "caregiver", "declined",
              {"person_id": p["id"], "shift_id": sid, "via": "offer" if offer else "map"})
    if offer:  # the agent hears about it and moves on to the next person
        run_bg(service.inbound_sms, p["id"], "Sorry, I can't take this one (declined in the app)")
    return {"declined": sid}


@app.post("/api/c/cancel/{sid}")
def api_cg_cancel(sid: str, r: Reason, request: Request, sf_live: str | None = Cookie(None)):
    p = me(sf_live, "caregiver")
    rate_limit(request)
    sh = store.shift(sid)
    if not sh or sh["caregiver_id"] != p["id"]:
        raise HTTPException(409, "That visit is not yours.")
    run_bg(service.app_cancel, p["id"], sid, r.reason.strip())
    return {"accepted": True}


# ------------------------------------------------------------------ pilot numbers and records

def admin(token: str) -> None:
    if not ADMIN_TOKEN or token != ADMIN_TOKEN:
        raise HTTPException(403, "Admin token required.")


@app.get("/api/pilot/stats")
def api_stats():
    db = store.db
    one = lambda q, *a: db.execute(q, a).fetchone()[0]
    reqs = [dict(r) for r in db.execute("SELECT s.*, i.created_at AS asked_at FROM shifts s "
                                        "JOIN request_info i ON i.shift_id = s.id")]
    filled_at = {}
    for e in store.events():
        if e["kind"] == "filled" and isinstance(e["detail"], dict):
            filled_at.setdefault(e["detail"].get("shift_id"), e["ts"])
    waits = sorted((datetime.fromisoformat(filled_at[r["id"]]) - datetime.fromisoformat(r["asked_at"])
                    ).total_seconds() / 60 for r in reqs if r["id"] in filled_at and r["asked_at"])
    accepted = [e for e in store.events() if e["kind"] == "accepted" and isinstance(e["detail"], dict)]
    return {
        "families": one("SELECT COUNT(*) FROM people WHERE role='family'"),
        "caregivers": one("SELECT COUNT(*) FROM people WHERE role='caregiver'"),
        "caregivers_online_now": len(store.online_ids()),
        "care_requests": len(reqs),
        "filled": sum(1 for r in reqs if r["status"] == "filled"),
        "cancelled_by_family": sum(1 for r in reqs if r["status"] == "cancelled"),
        "still_open": sum(1 for r in reqs if r["status"] in ("open", "needs_human")
                          and start_of(r) > store.now()),
        "expired_unfilled": sum(1 for r in reqs if r["status"] in ("open", "needs_human")
                                and start_of(r) <= store.now()),
        "median_minutes_to_fill": round(waits[len(waits) // 2], 1) if waits else None,
        "accepted_from_ai_offer": sum(1 for e in accepted if e["detail"].get("via") == "offer"),
        "accepted_from_map": sum(1 for e in accepted if e["detail"].get("via") == "map"),
        "ai_offers_sent": one("SELECT COUNT(*) FROM offers WHERE text != 'Claimed from the map'"),
        "declines": sum(1 for e in store.events() if e["kind"] == "declined"),
        "caregiver_cancellations": one("SELECT COUNT(*) FROM jobs WHERE caregiver_id IS NOT NULL"),
        "guardrail_blocks": one("SELECT COUNT(*) FROM events WHERE actor='guardrail'"),
        "engine": engine(),
    }


@app.get("/api/pilot/feed")
def api_feed(x_admin_token: str = Header(default="")):
    admin(x_admin_token)
    out = []
    for e in store.events()[-200:][::-1]:
        d = e["detail"] if isinstance(e["detail"], dict) else {}
        pid = d.get("person_id") or d.get("caregiver_id") or (d.get("args") or {}).get("caregiver_id")
        out.append({"ts": e["ts"], "actor": e["actor"], "kind": e["kind"], "who": name_of(pid) if pid else "",
                    "shift_id": d.get("shift_id") or (d.get("args") or {}).get("shift_id") or "",
                    "detail": json.dumps(d)[:240]})
    return out


@app.get("/api/pilot/export.csv")
def api_export(token: str = "", x_admin_token: str = Header(default="")):
    admin(x_admin_token or token)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["time", "actor", "event", "person_id", "person_name", "visit_id", "lat", "lon", "detail"])
    for e in store.events():
        d = e["detail"] if isinstance(e["detail"], dict) else {}
        pid = d.get("person_id") or d.get("caregiver_id") or (d.get("args") or {}).get("caregiver_id") or ""
        w.writerow([e["ts"], e["actor"], e["kind"], pid, name_of(pid) if pid else "",
                    d.get("shift_id") or (d.get("args") or {}).get("shift_id") or "",
                    d.get("lat", ""), d.get("lon", ""), json.dumps(d)])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=shiftfill_pilot_events.csv"})


@app.post("/api/pilot/settings")
def api_pilot_settings(body: dict, x_admin_token: str = Header(default="")):
    admin(x_admin_token)
    if body.get("engine") in ("rules", "llm"):
        store.set_meta("engine", body["engine"])
    return {"engine": engine()}


@app.post("/api/pilot/reset")
def api_pilot_reset(x_admin_token: str = Header(default="")):
    admin(x_admin_token)
    with busy:
        store.reset()
    return {"reset": True}
