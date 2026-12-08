"""Durable, tamper-evident event log (SQLite, hash-chained).

Every observable thing the agent does is an event. Run state is never stored
separately - it is *derived* by folding events (event sourcing), so:
  - a crashed run resumes by replaying its log (no lost or repeated tool calls)
  - the log is the HIPAA-style audit trail of PHI access
  - each event's hash covers the previous hash, so edits/deletions are detectable
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

GENESIS = "0" * 64


@dataclass(frozen=True)
class Event:
    run_id: str
    seq: int
    ts: float
    type: str
    payload: dict
    prev_hash: str
    hash: str


def _digest(prev: str, run_id: str, seq: int, type_: str, payload: dict) -> str:
    body = json.dumps({"p": prev, "r": run_id, "s": seq, "t": type_, "d": payload}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


class EventStore:
    def __init__(self, path: str | Path = ":memory:"):
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS events (
              run_id TEXT NOT NULL, seq INTEGER NOT NULL, ts REAL NOT NULL, type TEXT NOT NULL,
              payload TEXT NOT NULL, prev_hash TEXT NOT NULL, hash TEXT NOT NULL,
              PRIMARY KEY (run_id, seq));
            CREATE TABLE IF NOT EXISTS runs (
              run_id TEXT PRIMARY KEY, created REAL NOT NULL, patient TEXT, policy TEXT, manifest_hash TEXT);
            """
        )

    def new_run(self, patient: str, policy: str, manifest_hash: str) -> str:
        run_id = uuid.uuid4().hex[:12]
        self.db.execute("INSERT INTO runs VALUES (?,?,?,?,?)", (run_id, time.time(), patient, policy, manifest_hash))
        return run_id

    def append(self, run_id: str, type_: str, payload: dict) -> Event:
        with self._lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                row = self.db.execute("SELECT seq, hash FROM events WHERE run_id=? ORDER BY seq DESC LIMIT 1", (run_id,)).fetchone()
                seq, prev = (row[0] + 1, row[1]) if row else (0, GENESIS)
                h = _digest(prev, run_id, seq, type_, payload)
                ev = Event(run_id, seq, time.time(), type_, payload, prev, h)
                self.db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?)",
                                (run_id, seq, ev.ts, type_, json.dumps(payload, sort_keys=True), prev, h))
                self.db.execute("COMMIT")
            except Exception:
                self.db.execute("ROLLBACK")
                raise
        return ev

    def events(self, run_id: str) -> list[Event]:
        rows = self.db.execute("SELECT run_id, seq, ts, type, payload, prev_hash, hash FROM events WHERE run_id=? ORDER BY seq",
                               (run_id,)).fetchall()
        return [Event(r[0], r[1], r[2], r[3], json.loads(r[4]), r[5], r[6]) for r in rows]

    def verify_chain(self, run_id: str) -> tuple[bool, int | None]:
        """(ok, first_bad_seq). Recomputes every hash from the stored payloads."""
        prev = GENESIS
        for e in self.events(run_id):
            if e.prev_hash != prev or _digest(prev, e.run_id, e.seq, e.type, e.payload) != e.hash:
                return False, e.seq
            prev = e.hash
        return True, None

    def runs(self) -> list[dict]:
        rows = self.db.execute("SELECT run_id, created, patient, policy, manifest_hash FROM runs ORDER BY created DESC").fetchall()
        return [dict(zip(("run_id", "created", "patient", "policy", "manifest_hash"), r)) for r in rows]
