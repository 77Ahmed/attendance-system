"""Attendance reports as pandas DataFrames and CSV files."""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Union

ROSTER_COLUMNS = ["student_id", "name", "status", "first_seen", "confidence", "sightings", "snapshot"]
COURSE_COLUMNS = ["student_id", "name", "sessions", "present", "late", "absent", "attendance_pct"]


def _df(rows: List[dict], columns: List[str]):
    import pandas as pd
    return pd.DataFrame(rows, columns=columns)


def session_table(system, session_id: int):
    """DataFrame: every student with present / late / absent for one session."""
    return _df(system.session_roster(session_id), ROSTER_COLUMNS)


def session_summary(system, session_id: int) -> dict:
    rows = system.session_roster(session_id)
    n = len(rows)
    present = sum(r["status"] == "present" for r in rows)
    late = sum(r["status"] == "late" for r in rows)
    return {"session_id": int(session_id), "enrolled": n, "present": present, "late": late,
            "absent": n - present - late,
            "attendance_pct": round(100.0 * (present + late) / n, 1) if n else 0.0}


def course_summary(system, course: str):
    """DataFrame: attendance % per student across all sessions of a course."""
    return _df(system.course_stats(course), COURSE_COLUMNS)


def _write_csv(rows: List[dict], columns: List[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def export_session_csv(system, session_id: int, path: Optional[Union[str, Path]] = None) -> Path:
    rows = system.session_roster(session_id)        # raises ValueError for an unknown session
    if path is None:
        s = system.db.get_session(session_id)
        day = datetime.fromisoformat(s["start_time"]).strftime("%Y%m%d_%H%M")
        course = "".join(c if c.isalnum() else "_" for c in s["course"])
        path = system.cfg.reports_dir / f"session_{session_id}_{course}_{day}.csv"
    return _write_csv(rows, ROSTER_COLUMNS, Path(path))


def export_course_csv(system, course: str, path: Optional[Union[str, Path]] = None) -> Path:
    if path is None:
        safe = "".join(c if c.isalnum() else "_" for c in course)
        path = system.cfg.reports_dir / f"course_{safe}.csv"
    return _write_csv(system.course_stats(course), COURSE_COLUMNS, Path(path))
