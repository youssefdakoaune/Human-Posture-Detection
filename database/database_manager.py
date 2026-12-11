"""Stage 6: SQLite persistence for sessions, posture segments and alerts."""
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL, mode TEXT NOT NULL,
    started_at REAL NOT NULL, ended_at REAL);
CREATE TABLE IF NOT EXISTS posture_segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    person_id INTEGER NOT NULL, posture TEXT NOT NULL,
    start_ts REAL NOT NULL, end_ts REAL NOT NULL, duration_s REAL NOT NULL);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    person_id INTEGER NOT NULL, alert_type TEXT NOT NULL, severity TEXT NOT NULL,
    description TEXT NOT NULL, timestamp REAL NOT NULL, duration_s REAL);
CREATE INDEX IF NOT EXISTS idx_seg_session ON posture_segments(session_id);
CREATE INDEX IF NOT EXISTS idx_alert_session ON alerts(session_id);
"""


class DatabaseManager:
    """Thread-safe (the video worker writes, the GUI thread reads)."""

    def __init__(self, path):
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # ---------------------------------------------------------------- writes
    def _write(self, sql: str, params=()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur.lastrowid

    def start_session(self, source: str, mode: str) -> int:
        return self._write("INSERT INTO sessions(source, mode, started_at) VALUES (?,?,?)",
                           (source, mode, time.time()))

    def end_session(self, session_id: int) -> None:
        self._write("UPDATE sessions SET ended_at=? WHERE id=?", (time.time(), session_id))

    def log_posture_segment(self, session_id, person_id, posture, start_ts, end_ts) -> int:
        return self._write(
            "INSERT INTO posture_segments(session_id, person_id, posture, start_ts, end_ts, duration_s) "
            "VALUES (?,?,?,?,?,?)", (session_id, person_id, posture, start_ts, end_ts, max(0.0, end_ts - start_ts)))

    def log_alert(self, session_id, person_id, alert_type, severity, description, timestamp) -> int:
        return self._write(
            "INSERT INTO alerts(session_id, person_id, alert_type, severity, description, timestamp) "
            "VALUES (?,?,?,?,?,?)", (session_id, person_id, alert_type, severity, description, timestamp))

    def finish_alert(self, alert_id: int, duration_s: float) -> None:
        self._write("UPDATE alerts SET duration_s=? WHERE id=?", (duration_s, alert_id))

    # ----------------------------------------------------------------- reads
    def _read(self, sql: str, params=()) -> List[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    @staticmethod
    def _where(session_id: Optional[int]):
        return ("WHERE session_id=?", (session_id,)) if session_id is not None else ("", ())

    def get_sessions(self) -> List[sqlite3.Row]:
        return self._read("SELECT * FROM sessions ORDER BY id DESC")

    def get_alerts(self, session_id: Optional[int] = None, limit: int = 500) -> List[sqlite3.Row]:
        w, p = self._where(session_id)
        return self._read(f"SELECT * FROM alerts {w} ORDER BY timestamp DESC LIMIT ?", p + (limit,))

    def get_posture_segments(self, session_id: Optional[int] = None, limit: int = 500) -> List[sqlite3.Row]:
        w, p = self._where(session_id)
        return self._read(f"SELECT * FROM posture_segments {w} ORDER BY start_ts DESC LIMIT ?", p + (limit,))

    def get_posture_durations(self, session_id: Optional[int] = None) -> Dict[str, float]:
        w, p = self._where(session_id)
        rows = self._read(f"SELECT posture, SUM(duration_s) AS total FROM posture_segments {w} GROUP BY posture", p)
        return {r["posture"]: r["total"] for r in rows}

    def get_alert_counts(self, session_id: Optional[int] = None) -> Dict[str, int]:
        w, p = self._where(session_id)
        rows = self._read(f"SELECT alert_type, COUNT(*) AS n FROM alerts {w} GROUP BY alert_type", p)
        return {r["alert_type"]: r["n"] for r in rows}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
