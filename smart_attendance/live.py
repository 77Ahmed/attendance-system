"""Live webcam attendance in a desktop window (run locally: VS Code / terminal - not Colab).

    python -m smart_attendance live --course CS101 --mode single     # kiosk / door camera
    python -m smart_attendance live --course CS101 --mode group      # whole classroom

``LiveTracker`` holds the logic (no OpenCV needed, unit-tested); ``run_live`` adds the
camera loop and the window.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np

from .attendance import Recognition


@dataclass
class LiveEvent:
    kind: str                     # marked | already_marked | unknown
    student_id: Optional[str]
    name: Optional[str]
    status: Optional[str]         # present / late
    at: datetime

    @property
    def text(self) -> str:
        if self.kind == "marked":
            return f"MARKED {self.status.upper()}: {self.name}"
        if self.kind == "already_marked":
            return f"ALREADY MARKED: {self.name} ({self.status})"
        return "NOT RECOGNISED - please enroll first"


class LiveTracker:
    """Turns per-frame recognitions into attendance, confirming over several frames.

    single: only the closest face counts; it must be the same person in ``min_hits``
            consecutive analysed frames before they are marked.
    group:  every face counts; a student is marked after ``min_hits`` sightings within the
            last ``window`` analysed frames.
    Each student is written to the database once per run; later frames only show the status.
    """

    def __init__(self, system, session_id: int, mode: str = "single", min_hits: int = 3,
                 window: Optional[int] = None):
        if mode not in ("single", "group"):
            raise ValueError("mode must be 'single' or 'group'")
        self.system = system
        self.session = system._session(session_id)
        self.session_id = int(session_id)
        self.mode = mode
        self.min_hits = max(1, int(min_hits))
        self.window = max(self.min_hits, window or self.min_hits * 2)
        self._recent: deque = deque(maxlen=self.window)   # group: ids seen per analysed frame
        self._streak_id: Optional[str] = None             # single: current candidate ("?" = unknown)
        self._streak = 0
        self._last_unknown: Optional[datetime] = None
        self.marked: Dict[str, str] = {}                  # student_id -> status, this run
        self.events: List[LiveEvent] = []
        self.recognitions: List[Recognition] = []         # last analysed frame (for drawing)
        self.frames = 0

    # ------------------------------------------------------------------ logic
    def update(self, frame: np.ndarray, now: Optional[datetime] = None) -> List[LiveEvent]:
        """Analyse one frame; returns the new events (also appended to ``self.events``)."""
        now = now or self.system.now()
        self.frames += 1
        if self.mode == "single":
            img, rec, others = self.system.recognize_closest(frame)
            new = self._single(img, rec, now)
            self.recognitions = ([rec] if rec else []) + others
        else:
            img, recs = self.system.recognize(frame)
            new = self._group(img, recs, now)
            self.recognitions = recs
        self.events.extend(new)
        return new

    def _confirm(self, img, rec: Recognition, now: datetime) -> Optional[LiveEvent]:
        sid = rec.student_id
        if sid in self.marked:
            rec.status = self.marked[sid]
            return None
        self.system._mark(self.session, img, rec, now)
        self.marked[sid] = rec.status
        return LiveEvent("marked" if rec.newly_marked else "already_marked",
                         sid, rec.name, rec.status, now)

    def _unknown(self, img, rec: Recognition, now: datetime) -> Optional[LiveEvent]:
        interval = self.system.cfg.video_unknown_interval_s
        if self._last_unknown is not None and (now - self._last_unknown).total_seconds() < interval:
            return None
        self._last_unknown = now
        self.system._log_unknown(self.session_id, img, rec, now)
        return LiveEvent("unknown", None, None, None, now)

    def _single(self, img, rec: Optional[Recognition], now: datetime) -> List[LiveEvent]:
        key = (rec.student_id or "?") if rec is not None and rec.note is None else None
        if key is not None and key == self._streak_id:
            self._streak += 1
        else:
            self._streak_id, self._streak = key, (1 if key else 0)
        if key is None or self._streak < self.min_hits:
            if rec is not None and rec.is_known and rec.student_id in self.marked:
                rec.status = self.marked[rec.student_id]
            return []
        event = self._confirm(img, rec, now) if rec.is_known else self._unknown(img, rec, now)
        return [event] if event else []

    def _group(self, img, recs: List[Recognition], now: datetime) -> List[LiveEvent]:
        self._recent.append({r.student_id for r in recs if r.is_known})
        counts = Counter(sid for ids in self._recent for sid in ids)
        events, unknown_done = [], False
        for rec in recs:
            if rec.is_known:
                if counts[rec.student_id] >= self.min_hits:
                    event = self._confirm(img, rec, now)
                    if event:
                        events.append(event)
                elif rec.student_id in self.marked:
                    rec.status = self.marked[rec.student_id]
            elif rec.note is None and not unknown_done:
                self._unknown(img, rec, now)       # logged for review, no banner in a classroom
                unknown_done = True
        return events

    def summary(self) -> str:
        names = self.system.db.student_names()
        who = ", ".join(f"{names.get(s, s)} ({st})" for s, st in self.marked.items()) or "-"
        return (f"Session {self.session_id} ({self.mode} mode): {self.frames} frames analysed. "
                f"Marked: {who}")

    # ---------------------------------------------------------------- drawing
    def draw(self, frame: np.ndarray, banner_seconds: float = 3.0) -> np.ndarray:
        import cv2
        from .visualize import annotate
        out = annotate(frame, self.recognitions)
        h, w = out.shape[:2]
        header = (f"{self.session['course']} | session {self.session_id} | {self.mode} mode | "
                  f"marked {len(self.marked)} | Q = quit")
        cv2.rectangle(out, (0, 0), (w, 28), (40, 40, 40), -1)
        cv2.putText(out, header, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if self.events:
            ev = self.events[-1]
            if (self.system.now() - ev.at).total_seconds() <= banner_seconds:
                color = {"marked": (60, 170, 60), "already_marked": (150, 110, 40),
                         "unknown": (50, 50, 210)}[ev.kind]
                if ev.kind == "marked" and ev.status == "late":
                    color = (0, 140, 255)
                cv2.rectangle(out, (0, h - 50), (w, h), color, -1)
                cv2.putText(out, ev.text, (12, h - 17), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (255, 255, 255), 2, cv2.LINE_AA)
        return out


def run_live(system, session_id: int, camera: int = 0, mode: str = "single",
             frame_step: int = 2, min_hits: int = 3,
             title: str = "Smart Attendance - live (Q to quit)") -> str:
    """Open the webcam, recognise in real time, mark attendance. Press Q or ESC to stop."""
    import cv2
    tracker = LiveTracker(system, session_id, mode=mode, min_hits=min_hits)
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise ValueError(f"Cannot open camera {camera} (try --camera 1)")
    idx, window_seen = 0, False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % max(1, frame_step) == 0:
                tracker.update(frame)
            cv2.imshow(title, tracker.draw(frame))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            visible = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)
            if visible >= 1:
                window_seen = True
            elif window_seen:            # the window was closed with its X button
                break
            idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    return tracker.summary()
