"""Live pilot: real people, real time, real locations (rounded).

People sign up as a family or a caregiver with just a name and a location. A family's care request
becomes an open visit; online caregivers see it on their map and the agent also offers it to the best
matches. The first caregiver to accept gets it. Everything is recorded in the events table.

The agent, its tools and the hard rules are the same code as the demo: this store just builds the
"world" (caregivers, clients, visits) from the people table instead of a fake JSON file.
"""
from __future__ import annotations

import json
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from .store import SCHEMA, LockedDB, Store

TZ = ZoneInfo("Asia/Kolkata")
ROUND = 3  # decimal places for stored coordinates: about 110 m; shown to others with extra blur

LIVE_SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
  id TEXT PRIMARY KEY, role TEXT, name TEXT, lat REAL, lon REAL, skills TEXT DEFAULT '[]',
  token TEXT UNIQUE, created_at TEXT, consent INTEGER DEFAULT 0, user_agent TEXT
);
CREATE TABLE IF NOT EXISTS request_info (shift_id TEXT PRIMARY KEY, needs TEXT DEFAULT '[]', note TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS hidden (caregiver_id TEXT, shift_id TEXT, PRIMARY KEY (caregiver_id, shift_id));
"""

SKILLS = {
    "dementia": "Dementia care",
    "hoyer_lift": "Lifting and mobility help",
    "diabetes_care": "Diabetes care",
    "wound_care": "Wound dressing",
    "parkinsons": "Parkinson's care",
}


def clean_skills(skills: list[str]) -> list[str]:
    """Known skills by key, plus up to 3 typed-in ones stored as 'other:<text>'."""
    out, other = [], []
    for raw in skills:
        k = str(raw).strip()
        if k in SKILLS:
            out.append(k)
        elif k:
            t = " ".join(k.removeprefix("other:").split())[:30]
            if t and t.lower() not in [o.lower() for o in other]:
                other.append(t)
    return sorted(set(out)) + [f"other:{t}" for t in other[:3]]


def skill_label(k: str) -> str:
    return SKILLS.get(k, k.removeprefix("other:"))


class LiveStore(Store):
    live = True

    def __init__(self, path: str = ":memory:"):
        self.path = str(path)
        self.lock = threading.RLock()
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        self.db = LockedDB(conn, self.lock)
        with self.lock:
            self.db.executescript(SCHEMA + LIVE_SCHEMA)
            if not self.meta("mode"):
                self.set_meta("mode", "auto")        # first caregiver to accept gets the visit
                self.set_meta("engine", "rules")
                self.set_meta("simulate_caregivers", "0")
        self._ref = None

    # ------------------------------------------------------------ real clock

    def now(self) -> datetime:
        return datetime.now(TZ).replace(tzinfo=None, second=0, microsecond=0)

    def set_clock(self, when: datetime) -> None:  # real time can't be moved
        pass

    def advance(self, minutes: float) -> datetime:
        return self.now()

    def reset(self, clock: str | None = None) -> None:
        with self.lock:
            for t in ["shifts", "jobs", "offers", "messages", "approvals", "events", "client_notes",
                      "caregiver_status", "people", "request_info", "hidden"]:
                self.db.execute(f"DELETE FROM {t}")
            self.db.commit()
        self._ref = None

    # ------------------------------------------------------------ world built from people

    @property
    def ref(self) -> dict:
        if self._ref is None:
            cgs, cls = [], []
            past: dict[str, list[str]] = {}
            for r in self.db.execute("SELECT client_id, caregiver_id FROM shifts WHERE caregiver_id IS NOT NULL"):
                past.setdefault(r["client_id"], []).append(r["caregiver_id"])
            for p in self.db.execute("SELECT * FROM people ORDER BY created_at"):
                base = {"id": p["id"], "name": p["name"], "lat": p["lat"], "lon": p["lon"]}
                if p["role"] == "caregiver":
                    cgs.append({**base, "gender": None, "skills": json.loads(p["skills"] or "[]"),
                                "languages": ["English"], "pet_allergy": False, "max_weekly_hours": 60,
                                "reliability": 0.9})
                else:
                    cls.append({**base, "needs": [], "gender_required": None, "has_pets": False, "blocked": [],
                                "past_caregivers": sorted(set(past.get(p["id"], [])))})
            self._ref = {"week_start": self.now().date().isoformat(), "caregivers": cgs, "clients": cls,
                         "caregivers_by_id": {c["id"]: c for c in cgs}, "clients_by_id": {c["id"]: c for c in cls},
                         "shifts": []}
        return self._ref

    def _changed(self) -> None:
        self._ref = None

    def world(self) -> dict:
        w = dict(self.ref)
        needs = {r["shift_id"]: json.loads(r["needs"] or "[]") for r in self.db.execute("SELECT * FROM request_info")}
        w["shifts"] = [{**dict(r), "needs": needs.get(r["id"])} for r in self.db.execute("SELECT * FROM shifts")]
        return w

    def shift(self, shift_id: str) -> dict | None:
        sh = super().shift(shift_id)
        if sh is not None:
            sh["needs"] = self.request_info(shift_id)["needs"]
        return sh

    def update_shift(self, shift_id: str, **fields) -> None:
        super().update_shift(shift_id, **fields)
        self._changed()  # assignments change "worked with this family before"

    # ------------------------------------------------------------ people

    def join(self, role: str, name: str, lat: float, lon: float, skills: list[str], user_agent: str = "") -> dict:
        if role not in ("family", "caregiver"):
            raise ValueError("role must be family or caregiver")
        name = " ".join(name.split())[:40]
        if len(name) < 2:
            raise ValueError("please enter your name")
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("location looks wrong")
        skills = clean_skills(skills) if role == "caregiver" else []
        prefix = "CG" if role == "caregiver" else "FM"
        with self.lock:
            n = self.db.execute("SELECT COUNT(*) FROM people WHERE role=?", (role,)).fetchone()[0] + 1
            pid = f"{prefix}{n:03d}"
            while self.person(pid):
                n += 1
                pid = f"{prefix}{n:03d}"
            token = secrets.token_urlsafe(24)
            self.db.execute("INSERT INTO people VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (pid, role, name, round(lat, ROUND), round(lon, ROUND), json.dumps(skills), token,
                             self.now().isoformat(timespec="minutes"), 1, user_agent[:200]))
            self.db.commit()
        self._changed()
        self.log(None, role, "joined", {"person_id": pid, "name": name, "lat": round(lat, ROUND),
                                        "lon": round(lon, ROUND), "skills": skills})
        return {"id": pid, "token": token, "role": role, "name": name}

    def person(self, pid: str) -> dict | None:
        r = self.db.execute("SELECT * FROM people WHERE id=?", (pid,)).fetchone()
        return dict(r) if r else None

    def by_token(self, token: str) -> dict | None:
        if not token:
            return None
        r = self.db.execute("SELECT * FROM people WHERE token=?", (token,)).fetchone()
        return dict(r) if r else None

    def move(self, pid: str, lat: float, lon: float) -> None:
        with self.lock:
            self.db.execute("UPDATE people SET lat=?, lon=? WHERE id=?", (round(lat, ROUND), round(lon, ROUND), pid))
            self.db.commit()
        self._changed()
        self.log(None, "person", "moved", {"person_id": pid, "lat": round(lat, ROUND), "lon": round(lon, ROUND)})

    def set_skills(self, pid: str, skills: list[str]) -> None:
        with self.lock:
            self.db.execute("UPDATE people SET skills=? WHERE id=?", (json.dumps(clean_skills(skills)), pid))
            self.db.commit()
        self._changed()

    def forget(self, pid: str) -> None:
        """Delete a person's data: profile, messages, location history. Visits stay, without the name."""
        with self.lock:
            self.db.execute("DELETE FROM people WHERE id=?", (pid,))
            self.db.execute("DELETE FROM messages WHERE caregiver_id=?", (pid,))
            self.db.execute("DELETE FROM caregiver_status WHERE caregiver_id=?", (pid,))
            for r in self.db.execute("SELECT id, detail FROM events WHERE detail LIKE ?", (f'%"{pid}"%',)).fetchall():
                try:
                    d = json.loads(r["detail"])
                except (TypeError, json.JSONDecodeError):
                    continue
                for k in ("name", "lat", "lon", "text"):
                    d.pop(k, None)
                self.db.execute("UPDATE events SET detail=? WHERE id=?", (json.dumps(d), r["id"]))
            self.db.commit()
        self._changed()
        self.log(None, "person", "deleted_data", {"person_id": pid})

    # ------------------------------------------------------------ requests

    def add_request(self, family_id: str, start: datetime, hours: float, needs: list[str], note: str) -> str:
        end = start + timedelta(hours=hours)
        if end.date() != start.date():
            end = datetime.combine(start.date(), datetime.max.time()).replace(second=0, microsecond=0)
        sid = self.add_shift(family_id, start.date().isoformat(), start.strftime("%H:%M"), end.strftime("%H:%M"))
        with self.lock:
            self.db.execute("INSERT INTO request_info VALUES (?,?,?,?)",
                            (sid, json.dumps([n for n in needs if n in SKILLS]), note[:300], self.now_s()))
            self.db.commit()
        if note:
            self.set_notes(family_id, note[:300])
        return sid

    def request_info(self, sid: str) -> dict:
        r = self.db.execute("SELECT * FROM request_info WHERE shift_id=?", (sid,)).fetchone()
        return {"needs": json.loads(r["needs"]) if r else [], "note": r["note"] if r else "",
                "created_at": r["created_at"] if r else None}

    def hide(self, cg: str, sid: str) -> None:
        with self.lock:
            self.db.execute("INSERT OR IGNORE INTO hidden VALUES (?,?)", (cg, sid))
            self.db.commit()

    def hidden_for(self, cg: str) -> set[str]:
        return {r["shift_id"] for r in self.db.execute("SELECT shift_id FROM hidden WHERE caregiver_id=?", (cg,))}
