"""SQLite storage: students, face embeddings, sessions, attendance, unknown faces."""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    student_id  TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id  TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,
    source      TEXT,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_embeddings_student ON embeddings(student_id);
CREATE TABLE IF NOT EXISTS sessions (
    session_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    course              TEXT NOT NULL,
    start_time          TEXT NOT NULL,
    late_after_minutes  INTEGER NOT NULL,
    created_at          TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    session_id  INTEGER NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    student_id  TEXT NOT NULL REFERENCES students(student_id) ON DELETE CASCADE,
    status      TEXT NOT NULL CHECK (status IN ('present', 'late')),
    first_seen  TEXT NOT NULL,
    confidence  REAL NOT NULL,
    sightings   INTEGER NOT NULL DEFAULT 1,
    snapshot    TEXT,
    PRIMARY KEY (session_id, student_id)
);
CREATE TABLE IF NOT EXISTS unknown_faces (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER REFERENCES sessions(session_id) ON DELETE CASCADE,
    seen_at     TEXT NOT NULL,
    score       REAL,
    best_guess  TEXT,
    image_path  TEXT
);
"""

TimeLike = Union[datetime, str]


def _ts(value: Optional[TimeLike] = None) -> str:
    if value is None:
        value = datetime.now()
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    return str(value)


class AttendanceDB:
    def __init__(self, path: Union[str, Path] = ":memory:"):
        self.path = str(path)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def _write(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock, self.conn:
            return self.conn.execute(sql, params)

    def _read(self, sql: str, params: tuple = ()) -> List[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    # ---------------------------------------------------------------- students
    def upsert_student(self, student_id: str, name: str) -> None:
        self._write(
            "INSERT INTO students (student_id, name, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT(student_id) DO UPDATE SET name = excluded.name",
            (student_id, name, _ts()))

    def get_student(self, student_id: str) -> Optional[dict]:
        rows = self._read("SELECT * FROM students WHERE student_id = ?", (student_id,))
        return rows[0] if rows else None

    def list_students(self) -> List[dict]:
        return self._read(
            "SELECT s.student_id, s.name, s.created_at, COUNT(e.id) AS n_photos "
            "FROM students s LEFT JOIN embeddings e ON e.student_id = s.student_id "
            "GROUP BY s.student_id ORDER BY s.student_id")

    def student_names(self) -> Dict[str, str]:
        return {r["student_id"]: r["name"] for r in self._read("SELECT student_id, name FROM students")}

    def delete_student(self, student_id: str) -> bool:
        return self._write("DELETE FROM students WHERE student_id = ?", (student_id,)).rowcount > 0

    # -------------------------------------------------------------- embeddings
    def add_embedding(self, student_id: str, vector: np.ndarray, source: Optional[str] = None) -> int:
        blob = np.asarray(vector, dtype=np.float32).reshape(-1).tobytes()
        return self._write(
            "INSERT INTO embeddings (student_id, vector, source, created_at) VALUES (?, ?, ?, ?)",
            (student_id, blob, source, _ts())).lastrowid

    def delete_embeddings(self, student_id: str) -> int:
        return self._write("DELETE FROM embeddings WHERE student_id = ?", (student_id,)).rowcount

    def all_embeddings(self) -> List[Tuple[str, np.ndarray]]:
        with self._lock:
            rows = self.conn.execute("SELECT student_id, vector FROM embeddings ORDER BY id").fetchall()
        return [(r["student_id"], np.frombuffer(r["vector"], dtype=np.float32).copy()) for r in rows]

    # ---------------------------------------------------------------- sessions
    def create_session(self, course: str, start_time: TimeLike, late_after_minutes: int) -> int:
        return self._write(
            "INSERT INTO sessions (course, start_time, late_after_minutes, created_at) VALUES (?, ?, ?, ?)",
            (course, _ts(start_time), int(late_after_minutes), _ts())).lastrowid

    def get_session(self, session_id: int) -> Optional[dict]:
        rows = self._read("SELECT * FROM sessions WHERE session_id = ?", (int(session_id),))
        return rows[0] if rows else None

    def list_sessions(self, course: Optional[str] = None) -> List[dict]:
        if course:
            return self._read("SELECT * FROM sessions WHERE course = ? ORDER BY session_id DESC", (course,))
        return self._read("SELECT * FROM sessions ORDER BY session_id DESC")

    def list_courses(self) -> List[str]:
        return [r["course"] for r in self._read("SELECT DISTINCT course FROM sessions ORDER BY course")]

    # -------------------------------------------------------------- attendance
    def mark_attendance(self, session_id: int, student_id: str, status: str,
                        seen_at: TimeLike, confidence: float) -> Tuple[bool, str]:
        """Insert a mark once per (session, student). Returns (is_new, stored_status)."""
        with self._lock, self.conn:
            cur = self.conn.execute(
                "INSERT OR IGNORE INTO attendance "
                "(session_id, student_id, status, first_seen, confidence) VALUES (?, ?, ?, ?, ?)",
                (int(session_id), student_id, status, _ts(seen_at), float(confidence)))
            if cur.rowcount == 1:
                return True, status
            self.conn.execute(
                "UPDATE attendance SET sightings = sightings + 1, confidence = MAX(confidence, ?) "
                "WHERE session_id = ? AND student_id = ?",
                (float(confidence), int(session_id), student_id))
            row = self.conn.execute(
                "SELECT status FROM attendance WHERE session_id = ? AND student_id = ?",
                (int(session_id), student_id)).fetchone()
        return False, row["status"]

    def set_snapshot(self, session_id: int, student_id: str, path: str) -> None:
        self._write("UPDATE attendance SET snapshot = ? WHERE session_id = ? AND student_id = ?",
                    (path, int(session_id), student_id))

    def get_mark(self, session_id: int, student_id: str) -> Optional[dict]:
        rows = self._read("SELECT * FROM attendance WHERE session_id = ? AND student_id = ?",
                          (int(session_id), student_id))
        return rows[0] if rows else None

    def get_attendance(self, session_id: int) -> List[dict]:
        return self._read(
            "SELECT a.*, s.name FROM attendance a JOIN students s USING (student_id) "
            "WHERE a.session_id = ? ORDER BY a.first_seen", (int(session_id),))

    def course_attendance(self, course: str) -> List[dict]:
        return self._read(
            "SELECT a.* FROM attendance a JOIN sessions s USING (session_id) WHERE s.course = ?",
            (course,))

    def student_history(self, student_id: str) -> List[dict]:
        return self._read(
            "SELECT s.session_id, s.course, s.start_time, a.status, a.first_seen, a.confidence "
            "FROM sessions s LEFT JOIN attendance a "
            "  ON a.session_id = s.session_id AND a.student_id = ? "
            "ORDER BY s.start_time", (student_id,))

    # ----------------------------------------------------------- unknown faces
    def log_unknown(self, session_id: Optional[int], seen_at: TimeLike, score: float,
                    best_guess: Optional[str], image_path: Optional[str]) -> int:
        return self._write(
            "INSERT INTO unknown_faces (session_id, seen_at, score, best_guess, image_path) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, _ts(seen_at), float(score), best_guess, image_path)).lastrowid

    def count_unknown(self, session_id: Optional[int]) -> int:
        rows = self._read("SELECT COUNT(*) AS n FROM unknown_faces WHERE session_id IS ?", (session_id,))
        return int(rows[0]["n"])

    def list_unknown(self, session_id: Optional[int] = None) -> List[dict]:
        if session_id is None:
            return self._read("SELECT * FROM unknown_faces ORDER BY id")
        return self._read("SELECT * FROM unknown_faces WHERE session_id = ? ORDER BY id", (int(session_id),))
