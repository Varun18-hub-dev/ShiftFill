"""SQLite storage for the product: shifts, jobs, offers, messages, approvals, audit log, clock.

The agency week (caregivers, clients) is read-only reference data from world.json. Everything that
changes (who is assigned, offers, texts, decisions) lives in the database, so it survives restarts.

Time is a "demo clock" stored in the database: the fake agency week is in January 2027, so the clock
starts there and moves forward when the coordinator (or the simulator) advances it.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

from .generate import load_world

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS shifts (
  id TEXT PRIMARY KEY, client_id TEXT, caregiver_id TEXT, date TEXT, start TEXT, end TEXT,
  status TEXT DEFAULT 'scheduled'             -- scheduled | open | filled | needs_human | cancelled
);
CREATE TABLE IF NOT EXISTS caregiver_status (caregiver_id TEXT PRIMARY KEY, online INTEGER DEFAULT 0, since TEXT);
CREATE TABLE IF NOT EXISTS client_notes (client_id TEXT PRIMARY KEY, notes TEXT);
CREATE TABLE IF NOT EXISTS jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT, caregiver_id TEXT, inbound TEXT, shift_id TEXT,
  status TEXT,                                 -- running | waiting | approval | filled | needs_human
  created_at TEXT, updated_at TEXT, wake_at TEXT, steps INTEGER DEFAULT 0,
  conversation TEXT DEFAULT '[]', outcome TEXT, engine TEXT
);
CREATE TABLE IF NOT EXISTS offers (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER, shift_id TEXT, caregiver_id TEXT,
  status TEXT,                                 -- pending_approval | sent | accepted | declined | withdrawn | rejected
  text TEXT, sent_at TEXT, reply TEXT, replied_at TEXT
);
CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, caregiver_id TEXT, direction TEXT, text TEXT, job_id INTEGER,
  seen INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS approvals (
  id INTEGER PRIMARY KEY AUTOINCREMENT, job_id INTEGER, kind TEXT, payload TEXT,
  status TEXT DEFAULT 'pending', decided_by TEXT, decided_at TEXT, note TEXT
);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, job_id INTEGER, actor TEXT, kind TEXT, detail TEXT
);
"""

class _Rows:
    """Results fetched while holding the lock, so no cursor is shared between threads."""

    def __init__(self, rows, lastrowid):
        self._rows, self.lastrowid = rows, lastrowid

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)

    def __iter__(self):
        return iter(self._rows)


class LockedDB:
    """One SQLite connection shared by web requests, agent workers and the clock: every call is serialised."""

    def __init__(self, conn: sqlite3.Connection, lock):
        self.conn, self.lock = conn, lock

    def execute(self, q: str, args=()) -> _Rows:
        with self.lock:
            cur = self.conn.execute(q, args)
            return _Rows(cur.fetchall() if cur.description else [], cur.lastrowid)

    def executemany(self, q: str, rows) -> None:
        with self.lock:
            self.conn.executemany(q, rows)

    def executescript(self, script: str) -> None:
        with self.lock:
            self.conn.executescript(script)

    def commit(self) -> None:
        with self.lock:
            self.conn.commit()


MODES = {
    "approve_offers": "Coordinator approves every offer and the final assignment",
    "approve_assignment": "Agent sends offers; coordinator approves the final assignment",
    "auto": "Fully automatic (still inside the hard rules)",
}


class Store:
    def __init__(self, path: str | Path = ":memory:", world_path: str | Path = "data/world.json"):
        self.path = str(path)
        self.lock = threading.RLock()
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        self.db = LockedDB(conn, self.lock)
        self.ref = load_world(world_path)  # caregivers and clients
        with self.lock:
            self.db.executescript(SCHEMA)
            if not self.db.execute("SELECT 1 FROM shifts LIMIT 1").fetchone():
                self.reset()

    # ------------------------------------------------------------ setup

    def reset(self, clock: str | None = None) -> None:
        with self.lock:
            for t in ["shifts", "jobs", "offers", "messages", "approvals", "events", "client_notes", "meta",
                      "caregiver_status"]:
                self.db.execute(f"DELETE FROM {t}")
            self.db.executemany(
                "INSERT INTO shifts (id, client_id, caregiver_id, date, start, end) VALUES (?,?,?,?,?,?)",
                [(s["id"], s["client_id"], s["caregiver_id"], s["date"], s["start"], s["end"])
                 for s in self.ref["shifts"]])
            self.set_meta("clock", clock or f"{self.ref['week_start']}T07:00")
            self.set_meta("mode", "approve_assignment")
            self.set_meta("engine", "rules")
            self.set_meta("simulate_caregivers", "1")
            self.db.commit()

    def set_meta(self, key: str, value: str) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, str(value)))
            self.db.commit()

    def meta(self, key: str, default: str = "") -> str:
        r = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    # ------------------------------------------------------------ clock

    def now(self) -> datetime:
        return datetime.fromisoformat(self.meta("clock"))

    def now_s(self) -> str:
        return self.now().isoformat(timespec="minutes")

    def set_clock(self, when: datetime) -> None:
        self.set_meta("clock", when.isoformat(timespec="minutes"))

    def advance(self, minutes: float) -> datetime:
        t = self.now() + timedelta(minutes=minutes)
        self.set_clock(t)
        return t

    # ------------------------------------------------------------ world view for the rules

    def world(self) -> dict:
        """The world dict the hard rules expect, with CURRENT assignments from the database.
        Open shifts have no caregiver, so they don't count against anyone's hours or calendar."""
        rows = self.db.execute("SELECT * FROM shifts").fetchall()
        w = dict(self.ref)
        w["shifts"] = [dict(r) for r in rows]
        return w

    def shift(self, shift_id: str) -> dict | None:
        r = self.db.execute("SELECT * FROM shifts WHERE id=?", (shift_id,)).fetchone()
        return dict(r) if r else None

    def update_shift(self, shift_id: str, **fields) -> None:
        with self.lock:
            sets = ", ".join(f"{k}=?" for k in fields)
            self.db.execute(f"UPDATE shifts SET {sets} WHERE id=?", (*fields.values(), shift_id))
            self.db.commit()

    def add_shift(self, client_id: str, day: str, start: str, end: str) -> str:
        with self.lock:
            n = self.db.execute("SELECT COUNT(*) FROM shifts").fetchone()[0] + 1
            sid = f"SH{n:03d}"
            while self.shift(sid):
                n += 1
                sid = f"SH{n:03d}"
            self.db.execute("INSERT INTO shifts (id, client_id, caregiver_id, date, start, end, status) "
                            "VALUES (?,?,?,?,?,?, 'open')", (sid, client_id, None, day, start, end))
            self.db.commit()
            return sid

    def cancellers(self, shift_id: str) -> set[str]:
        """Everyone who has cancelled this visit at some point (each cancellation starts a new job)."""
        return {r["caregiver_id"] for r in self.db.execute(
            "SELECT caregiver_id FROM jobs WHERE shift_id=? AND caregiver_id IS NOT NULL", (shift_id,))}

    def job_for_shift(self, shift_id: str) -> dict | None:
        r = self.db.execute("SELECT id FROM jobs WHERE shift_id=? ORDER BY id DESC LIMIT 1", (shift_id,)).fetchone()
        return self.job(r["id"]) if r else None

    # ------------------------------------------------------------ caregiver presence

    def set_online(self, caregiver_id: str, online: bool) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO caregiver_status VALUES (?,?,?)",
                            (caregiver_id, int(online), self.now_s()))
            self.db.commit()

    def online_ids(self) -> set[str]:
        return {r["caregiver_id"] for r in self.db.execute("SELECT caregiver_id FROM caregiver_status WHERE online=1")}

    def notes(self, client_id: str) -> str:
        r = self.db.execute("SELECT notes FROM client_notes WHERE client_id=?", (client_id,)).fetchone()
        return r["notes"] if r else ""

    def set_notes(self, client_id: str, notes: str) -> None:
        with self.lock:
            self.db.execute("INSERT OR REPLACE INTO client_notes VALUES (?,?)", (client_id, notes))
            self.db.commit()

    # ------------------------------------------------------------ jobs

    def create_job(self, caregiver_id: str, inbound: str, engine: str) -> int:
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO jobs (caregiver_id, inbound, status, created_at, updated_at, engine) VALUES (?,?,?,?,?,?)",
                (caregiver_id, inbound, "running", self.now_s(), self.now_s(), engine))
            self.db.commit()
            return cur.lastrowid

    def job(self, job_id: int) -> dict:
        r = dict(self.db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
        r["conversation"] = json.loads(r["conversation"])
        return r

    def update_job(self, job_id: int, **fields) -> None:
        if "conversation" in fields:
            fields["conversation"] = json.dumps(fields["conversation"])
        fields["updated_at"] = self.now_s()
        with self.lock:
            sets = ", ".join(f"{k}=?" for k in fields)
            self.db.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), job_id))
            self.db.commit()

    def jobs(self, status: str | None = None) -> list[dict]:
        q, args = "SELECT id, caregiver_id, inbound, shift_id, status, created_at, updated_at, wake_at, steps, outcome, engine FROM jobs", ()
        if status:
            q, args = q + " WHERE status=?", (status,)
        return [dict(r) for r in self.db.execute(q + " ORDER BY id DESC", args)]

    def active_job_for_offer(self, caregiver_id: str) -> int | None:
        r = self.db.execute(
            "SELECT o.job_id FROM offers o JOIN jobs j ON j.id=o.job_id WHERE o.caregiver_id=? AND "
            "o.status IN ('sent') AND j.status NOT IN ('filled','needs_human','closed') ORDER BY o.id DESC LIMIT 1",
            (caregiver_id,)).fetchone()
        return r["job_id"] if r else None

    # ------------------------------------------------------------ offers

    def add_offer(self, job_id: int, shift_id: str, caregiver_id: str, text: str, status: str) -> int:
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO offers (job_id, shift_id, caregiver_id, status, text, sent_at) VALUES (?,?,?,?,?,?)",
                (job_id, shift_id, caregiver_id, status, text, self.now_s() if status == "sent" else None))
            self.db.commit()
            return cur.lastrowid

    def offers(self, job_id: int) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM offers WHERE job_id=? ORDER BY id", (job_id,))]

    def offer_for(self, job_id: int, caregiver_id: str) -> dict | None:
        r = self.db.execute("SELECT * FROM offers WHERE job_id=? AND caregiver_id=? ORDER BY id DESC LIMIT 1",
                            (job_id, caregiver_id)).fetchone()
        return dict(r) if r else None

    def update_offer(self, offer_id: int, **fields) -> None:
        with self.lock:
            sets = ", ".join(f"{k}=?" for k in fields)
            self.db.execute(f"UPDATE offers SET {sets} WHERE id=?", (*fields.values(), offer_id))
            self.db.commit()

    # ------------------------------------------------------------ messages

    def add_message(self, caregiver_id: str, direction: str, text: str, job_id: int | None = None) -> int:
        with self.lock:
            cur = self.db.execute("INSERT INTO messages (ts, caregiver_id, direction, text, job_id) VALUES (?,?,?,?,?)",
                                  (self.now_s(), caregiver_id, direction, text, job_id))
            self.db.commit()
            return cur.lastrowid

    def messages(self, caregiver_id: str | None = None, job_id: int | None = None) -> list[dict]:
        q, args = "SELECT * FROM messages WHERE 1=1", []
        if caregiver_id:
            q, args = q + " AND caregiver_id=?", args + [caregiver_id]
        if job_id is not None:
            q, args = q + " AND job_id=?", args + [job_id]
        return [dict(r) for r in self.db.execute(q + " ORDER BY id", args)]

    def unseen_replies(self, job_id: int) -> list[dict]:
        with self.lock:
            rows = [dict(r) for r in self.db.execute(
                "SELECT * FROM messages WHERE job_id=? AND direction='in' AND seen=0 ORDER BY id", (job_id,))]
            self.db.execute("UPDATE messages SET seen=1 WHERE job_id=? AND direction='in'", (job_id,))
            self.db.commit()
            return rows

    # ------------------------------------------------------------ approvals

    def add_approval(self, job_id: int, kind: str, payload: dict) -> int:
        with self.lock:
            cur = self.db.execute("INSERT INTO approvals (job_id, kind, payload) VALUES (?,?,?)",
                                  (job_id, kind, json.dumps(payload)))
            self.db.commit()
            return cur.lastrowid

    def approvals(self, status: str | None = "pending", job_id: int | None = None) -> list[dict]:
        q, args = "SELECT * FROM approvals WHERE 1=1", []
        if status:
            q, args = q + " AND status=?", args + [status]
        if job_id is not None:
            q, args = q + " AND job_id=?", args + [job_id]
        out = []
        for r in self.db.execute(q + " ORDER BY id", args):
            d = dict(r)
            d["payload"] = json.loads(d["payload"])
            out.append(d)
        return out

    def approval(self, approval_id: int) -> dict | None:
        rows = [a for a in self.approvals(status=None) if a["id"] == approval_id]
        return rows[0] if rows else None

    def decide_approval(self, approval_id: int, approved: bool, by: str, note: str = "") -> None:
        with self.lock:
            self.db.execute("UPDATE approvals SET status=?, decided_by=?, decided_at=?, note=? WHERE id=?",
                            ("approved" if approved else "rejected", by, self.now_s(), note, approval_id))
            self.db.commit()

    # ------------------------------------------------------------ audit log

    def log(self, job_id: int | None, actor: str, kind: str, detail: dict | str | None = None) -> None:
        with self.lock:
            self.db.execute("INSERT INTO events (ts, job_id, actor, kind, detail) VALUES (?,?,?,?,?)",
                            (self.now_s(), job_id, actor, kind,
                             json.dumps(detail, default=str) if not isinstance(detail, str) else detail))
            self.db.commit()

    def events(self, job_id: int | None = None, after_id: int = 0) -> list[dict]:
        q, args = "SELECT * FROM events WHERE id>?", [after_id]
        if job_id is not None:
            q, args = q + " AND job_id=?", args + [job_id]
        out = []
        for r in self.db.execute(q + " ORDER BY id", args):
            d = dict(r)
            try:
                d["detail"] = json.loads(d["detail"]) if d["detail"] else None
            except json.JSONDecodeError:
                pass
            out.append(d)
        return out
