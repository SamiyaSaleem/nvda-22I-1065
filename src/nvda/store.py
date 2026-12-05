from __future__ import annotations
import json
import sqlite3
import threading
from pathlib import Path
import pandas as pd
from .data import REQUIRED_COLUMNS
from .registry import utcnow

SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
  session_id TEXT NOT NULL, event_id TEXT NOT NULL, payload TEXT NOT NULL,
  status TEXT NOT NULL, receipt TEXT, attempts INTEGER NOT NULL DEFAULT 0,
  last_http_status INTEGER, last_error TEXT, created_at TEXT, updated_at TEXT,
  PRIMARY KEY (session_id, event_id));
CREATE TABLE IF NOT EXISTS outbox (
  evidence_id TEXT PRIMARY KEY, session_id TEXT, payload TEXT NOT NULL, status TEXT NOT NULL,
  receipt TEXT, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS bars (
  date TEXT PRIMARY KEY, open REAL, high REAL, low REAL, close REAL, volume INTEGER);
CREATE TABLE IF NOT EXISTS predictions (
  session_id TEXT NOT NULL, event_id TEXT NOT NULL, as_of TEXT, target_date TEXT, status TEXT,
  probability_up REAL, baseline_prob REAL, model_version TEXT, outcome INTEGER, settled_at TEXT,
  PRIMARY KEY (session_id, event_id));
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)

    def _q(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    def get(self, key: str, default=None):
        rows = self._q("SELECT value FROM kv WHERE key=?", (key,))
        return json.loads(rows[0][0]) if rows else default

    def set(self, key: str, value) -> None:
        self._q("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value, default=str)))

    def submission(self, session_id: str, event_id: str) -> dict | None:
        rows = self._q("SELECT payload,status,receipt,attempts,last_http_status,last_error FROM submissions "
                       "WHERE session_id=? AND event_id=?", (session_id, event_id))
        if not rows:
            return None
        payload, status, receipt, attempts, http, err = rows[0]
        return {"payload": json.loads(payload), "status": status,
                "receipt": json.loads(receipt) if receipt else None, "attempts": attempts,
                "last_http_status": http, "last_error": err}

    def create_submission(self, session_id: str, event_id: str, payload: dict) -> bool:
        """Insert the decision. Returns False if a decision already exists (never overwritten)."""
        now = utcnow()
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO submissions(session_id,event_id,payload,status,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?)", (session_id, event_id, json.dumps(payload), "PENDING", now, now))
            return cur.rowcount == 1

    def update_submission(self, session_id: str, event_id: str, *, status: str, receipt=None,
                          http_status=None, error=None, increment: bool = True) -> None:
        self._q("UPDATE submissions SET status=?, receipt=COALESCE(?,receipt), attempts=attempts+?, "
                "last_http_status=?, last_error=?, updated_at=? WHERE session_id=? AND event_id=?",
                (status, json.dumps(receipt) if receipt else None, 1 if increment else 0, http_status,
                 error, utcnow(), session_id, event_id))

    def pending_submissions(self) -> list[dict]:
        rows = self._q("SELECT session_id,event_id FROM submissions WHERE status='PENDING'")
        return [{"session_id": s, "event_id": e} for s, e in rows]

    def enqueue_evidence(self, evidence_id: str, session_id: str, payload: dict) -> None:
        now = utcnow()
        self._q("INSERT OR IGNORE INTO outbox(evidence_id,session_id,payload,status,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?)", (evidence_id, session_id, json.dumps(payload), "PENDING", now, now))

    def pending_evidence(self, limit: int = 50) -> list[dict]:
        rows = self._q("SELECT evidence_id,payload,attempts FROM outbox WHERE status='PENDING' "
                       "ORDER BY created_at LIMIT ?", (limit,))
        return [{"evidence_id": e, "payload": json.loads(p), "attempts": a} for e, p, a in rows]

    def update_evidence(self, evidence_id: str, *, status: str, receipt=None, error=None) -> None:
        self._q("UPDATE outbox SET status=?, receipt=COALESCE(?,receipt), attempts=attempts+1, last_error=?, "
                "updated_at=? WHERE evidence_id=?",
                (status, json.dumps(receipt) if receipt else None, error, utcnow(), evidence_id))

    def count_evidence(self, status: str) -> int:
        return self._q("SELECT COUNT(*) FROM outbox WHERE status=?", (status,))[0][0]

    def history(self) -> pd.DataFrame:
        rows = self._q("SELECT date,open,high,low,close,volume FROM bars ORDER BY date")
        return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)

    def replace_history(self, df: pd.DataFrame) -> None:
        with self._lock:
            self._conn.execute("BEGIN")
            self._conn.execute("DELETE FROM bars")
            self._conn.executemany("INSERT INTO bars VALUES(?,?,?,?,?,?)",
                                   [tuple(r) for r in df[REQUIRED_COLUMNS].itertuples(index=False)])
            self._conn.execute("COMMIT")

  
    def record_prediction(self, session_id, event_id, as_of, target_date, status, prob, baseline,
                          model_version) -> None:
        self._q("INSERT OR IGNORE INTO predictions(session_id,event_id,as_of,target_date,status,"
                "probability_up,baseline_prob,model_version) VALUES(?,?,?,?,?,?,?,?)",
                (session_id, event_id, as_of, target_date, status, prob, baseline, model_version))

    def unsettled(self) -> list[dict]:
        rows = self._q("SELECT session_id,event_id,as_of,target_date FROM predictions WHERE outcome IS NULL")
        return [dict(zip(("session_id", "event_id", "as_of", "target_date"), r)) for r in rows]

    def settle(self, session_id, event_id, outcome: int) -> None:
        self._q("UPDATE predictions SET outcome=?, settled_at=? WHERE session_id=? AND event_id=?",
                (int(outcome), utcnow(), session_id, event_id))

    def matured(self) -> list[dict]:
        rows = self._q("SELECT event_id,as_of,probability_up,baseline_prob,outcome,status FROM predictions "
                       "WHERE outcome IS NOT NULL ORDER BY as_of")
        return [dict(zip(("event_id", "as_of", "probability_up", "baseline_prob", "outcome", "status"), r))
                for r in rows]
