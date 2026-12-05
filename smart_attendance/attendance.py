"""AttendanceSystem: enrollment, sessions and attendance marking from images and video.

OpenCV is imported lazily, so the pure logic (matching, rules, database) also runs
without it - that is how tests/test_core.py runs with numpy only.
"""
from __future__ import annotations

import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

from .config import Config
from .database import AttendanceDB
from .matcher import FaceGallery

TimeLike = Union[datetime, str]


# ----------------------------------------------------------------- results
@dataclass
class Recognition:
    face: Any                       # DetectedFace (box, landmarks, score, embedding)
    student_id: Optional[str]       # None = unknown
    name: Optional[str]
    score: float                    # cosine similarity to best candidate
    best_guess: Optional[str] = None
    status: Optional[str] = None    # present / late once marked
    newly_marked: bool = False
    note: Optional[str] = None      # e.g. "too small" when the face was not recognised

    @property
    def is_known(self) -> bool:
        return self.student_id is not None


@dataclass
class EnrollReport:
    student_id: str
    name: str
    accepted: int = 0
    rejected: List[Tuple[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.accepted > 0

    def summary(self) -> str:
        lines = [f"{self.student_id} ({self.name}): {self.accepted} photo(s) accepted, "
                 f"{len(self.rejected)} rejected"]
        lines += [f"  rejected {src}: {why}" for src, why in self.rejected]
        lines += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(lines)


@dataclass
class MarkResult:
    session_id: int
    recognitions: List[Recognition]
    newly_marked: List[str]
    annotated: Optional[np.ndarray] = None

    @property
    def known(self) -> List[Recognition]:
        return [r for r in self.recognitions if r.is_known]

    @property
    def unknown(self) -> List[Recognition]:
        return [r for r in self.recognitions if not r.is_known and r.note is None]

    def summary(self) -> str:
        names = ", ".join(f"{r.name} ({r.status})" for r in self.known if r.newly_marked) or "-"
        return (f"Session {self.session_id}: {len(self.recognitions)} face(s), "
                f"{len(self.known)} recognised, {len(self.unknown)} unknown. "
                f"Newly marked: {names}")


@dataclass
class CheckInResult:
    """Result of single-person mode (one student at a time)."""
    session_id: int
    outcome: str                    # marked | already_marked | unknown | no_face | too_small
    faces_found: int
    recognition: Optional[Recognition] = None
    first_seen: Optional[str] = None
    seen_at: Optional[datetime] = None
    annotated: Optional[np.ndarray] = None

    @property
    def student_id(self) -> Optional[str]:
        return self.recognition.student_id if self.recognition else None

    @property
    def name(self) -> Optional[str]:
        return self.recognition.name if self.recognition else None

    @property
    def score(self) -> float:
        return self.recognition.score if self.recognition else 0.0

    @property
    def status(self) -> Optional[str]:
        """Attendance status (present / late) when the student is marked."""
        return self.recognition.status if self.recognition else None

    @property
    def ok(self) -> bool:
        return self.outcome in ("marked", "already_marked")

    @property
    def message(self) -> str:
        r = self.recognition
        if self.outcome == "marked":
            msg = (f"MARKED {r.status.upper()}: {r.name} ({r.student_id}) at "
                   f"{self.seen_at:%H:%M:%S} - match {r.score:.2f}")
        elif self.outcome == "already_marked":
            first = self.first_seen[11:19] if self.first_seen else "?"
            msg = f"ALREADY MARKED: {r.name} ({r.student_id}) was marked {r.status} at {first}"
        elif self.outcome == "unknown":
            msg = f"NOT RECOGNISED (best match {r.score:.2f}) - try again or enroll first"
        elif self.outcome == "too_small":
            msg = f"FACE TOO SMALL ({r.face.size}px) - move closer to the camera"
        else:
            msg = "NO FACE FOUND - look straight at the camera"
        if self.faces_found > 1 and self.outcome != "no_face":
            msg += f" [{self.faces_found} faces in view: only the closest person counts]"
        return msg


@dataclass
class VideoResult:
    session_id: int
    frames_total: int
    frames_analyzed: int
    marked: Dict[str, dict]
    hits: Dict[str, int]
    output_path: Optional[Path] = None

    def summary(self) -> str:
        who = ", ".join(f"{m['name']} ({m['status']} @ {m['video_time_s']:.1f}s)"
                        for m in self.marked.values()) or "-"
        return (f"Session {self.session_id}: analysed {self.frames_analyzed}/{self.frames_total} frames. "
                f"Marked: {who}")


# -------------------------------------------------------------------- helpers
_ID_PREFIX = re.compile(r"^([A-Za-z]*\d+[A-Za-z0-9-]*)[_ ](.+)$")


def parse_person_folder(folder_name: str) -> Tuple[str, str]:
    """'S001_Ali_Khan' -> ('S001', 'Ali Khan'); 'Ali_Khan' -> ('Ali_Khan', 'Ali Khan')."""
    m = _ID_PREFIX.match(folder_name)
    if m:
        return m.group(1), m.group(2).replace("_", " ").strip()
    return folder_name, folder_name.replace("_", " ").strip()


def _course_name(course: Optional[str]) -> str:
    return (course or "").strip() or "General"


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))[:80] or "x"


def _zone(tz: Optional[str]):
    if not tz:
        return None              # machine clock (UTC on Google Colab)
    from zoneinfo import ZoneInfo
    try:
        return ZoneInfo(tz)
    except Exception as exc:     # ZoneInfoNotFoundError is a KeyError
        raise ValueError(f"Unknown timezone {tz!r} - use a name like 'Asia/Karachi'") from exc


def _parse_time(value: TimeLike, tz: Optional[str] = None) -> datetime:
    """datetime / ISO string -> naive datetime. Times that carry a UTC offset are converted
    to ``tz`` (or the machine's local time) so every stored time uses one clock."""
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if dt.tzinfo is not None:
        dt = dt.astimezone(_zone(tz)).replace(tzinfo=None)
    return dt


def _person_dirs(root: Path) -> List[Path]:
    """Sub-folders of root, skipping hidden / system folders such as .ipynb_checkpoints."""
    return sorted(p for p in Path(root).iterdir()
                  if p.is_dir() and not p.name.startswith((".", "__")))


# ---------------------------------------------------------------- the system
class AttendanceSystem:
    def __init__(self, config: Optional[Config] = None, engine: Any = None):
        self.cfg = config or Config()
        _zone(self.cfg.timezone)          # fail fast on a misspelled timezone
        self.cfg.ensure_dirs()
        self.db = AttendanceDB(self.cfg.db_path)
        self._engine = engine
        self._gallery: Optional[FaceGallery] = None
        self._lock = threading.RLock()   # OpenCV DNN objects are not thread-safe

    # ---------------------------------------------------------------- plumbing
    def now(self) -> datetime:
        """Current time (naive) in ``cfg.timezone``, or the machine clock when unset."""
        return datetime.now(_zone(self.cfg.timezone)).replace(tzinfo=None)

    def _time(self, value: TimeLike) -> datetime:
        return _parse_time(value, self.cfg.timezone)

    @property
    def engine(self):
        if self._engine is None:
            from .face_engine import FaceEngine
            self._engine = FaceEngine(self.cfg)
        return self._engine

    @property
    def gallery(self) -> FaceGallery:
        if self._gallery is None:
            self._gallery = FaceGallery(self.db.all_embeddings())
        return self._gallery

    def refresh(self) -> None:
        self._gallery = None

    @staticmethod
    def _load(image) -> np.ndarray:
        if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3 \
                and image.dtype == np.uint8:
            return image
        from .imaging import load_image
        return load_image(image)

    # -------------------------------------------------------------- enrollment
    def enroll(self, student_id: str, name: str, images: Iterable, replace: bool = False) -> EnrollReport:
        """Add face photos for a student. Each photo should show the student clearly;
        when a photo has several faces the largest one is used.
        ``replace=True`` swaps the stored face photos (attendance history is kept)."""
        student_id, name = str(student_id).strip(), str(name).strip()
        if not student_id or not name:
            raise ValueError("student_id and name are required")
        report = EnrollReport(student_id, name)
        accepted: List[Tuple[str, np.ndarray]] = []

        for i, item in enumerate(images):
            label = Path(item).name if isinstance(item, (str, Path)) else f"image_{i + 1}"
            try:
                img = self._load(item)
            except Exception as exc:
                report.rejected.append((label, f"unreadable ({exc})"))
                continue
            with self._lock:
                faces = self.engine.detect(img)
                if not faces:
                    report.rejected.append((label, "no face detected"))
                    continue
                face = max(faces, key=lambda f: f.area)
                if len(faces) > 1:
                    report.warnings.append(f"{label}: {len(faces)} faces found, used the largest")
                if face.size < self.cfg.min_face_size:
                    report.rejected.append((label, f"face too small ({face.size}px < {self.cfg.min_face_size}px)"))
                    continue
                accepted.append((label, self.engine.embed(img, face)))

        if not accepted:
            return report

        E = np.stack([e for _, e in accepted])
        # Smart check 1: does this face already belong to another enrolled student?
        if len(self.gallery):
            matches = self.gallery.identify(E, self.cfg.match_threshold, unique=False)
            others = Counter(m.student_id for m in matches if m.student_id and m.student_id != student_id)
            for other, n in others.items():
                report.warnings.append(f"{n} photo(s) look like already-enrolled student {other} "
                                       f"(possible duplicate enrollment)")
        # Smart check 2: are all photos the same person?
        if len(accepted) >= 3:
            sims = E @ E.T
            mean_to_rest = (sims.sum(axis=1) - 1.0) / (len(accepted) - 1)
            for (label, _), s in zip(accepted, mean_to_rest):
                if s < self.cfg.match_threshold * 0.6:
                    report.warnings.append(f"{label}: looks different from the other photos (sim {s:.2f})")

        self.db.upsert_student(student_id, name)
        if replace:
            self.db.delete_embeddings(student_id)
        for label, emb in accepted:
            self.db.add_embedding(student_id, emb, source=label)
        report.accepted = len(accepted)
        self.refresh()
        return report

    def enroll_folder(self, root: Union[str, Path]) -> List[EnrollReport]:
        """Enroll from ``root/<ID>_<Name>/*.jpg`` (or ``root/<Name>/*.jpg``)."""
        from .imaging import list_images
        root = Path(root)
        if not root.is_dir():
            raise ValueError(f"Not a folder: {root}")
        reports = []
        for person in _person_dirs(root):
            images = list_images(person)
            if images:
                sid, name = parse_person_folder(person.name)
                reports.append(self.enroll(sid, name, images))
        return reports

    def students(self) -> List[dict]:
        return self.db.list_students()

    def delete_student(self, student_id: str) -> bool:
        ok = self.db.delete_student(student_id)
        self.refresh()
        return ok

    # ---------------------------------------------------------------- sessions
    def start_session(self, course: str, start_time: Optional[TimeLike] = None,
                      late_after_minutes: Optional[int] = None) -> int:
        start = self._time(start_time) if start_time else self.now()
        late = self.cfg.late_after_minutes if late_after_minutes is None else late_after_minutes
        return self.db.create_session(_course_name(course), start, late)

    def session_for_day(self, course: str, day: Optional[date] = None) -> int:
        """Latest session of ``course`` on ``day`` (today), creating one if needed."""
        course = _course_name(course)
        day = day or self.now().date()
        for s in self.db.list_sessions(course):
            if _parse_time(s["start_time"]).date() == day:
                return int(s["session_id"])
        return self.start_session(course)

    def _session(self, session_id: int) -> dict:
        session = self.db.get_session(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} does not exist")
        return session

    @staticmethod
    def status_for(session: dict, seen_at: datetime) -> str:
        start = _parse_time(session["start_time"])
        deadline = start + timedelta(minutes=int(session["late_after_minutes"]))
        return "late" if seen_at > deadline else "present"

    # ------------------------------------------------------------- recognition
    def recognize(self, image) -> Tuple[np.ndarray, List[Recognition]]:
        """Detect + identify every face in an image (no attendance is written)."""
        img = self._load(image)
        with self._lock:
            faces = self.engine.analyze(img)
        usable = [f for f in faces if f.embedding is not None]
        gallery = self.gallery
        matches = iter(gallery.identify(np.stack([f.embedding for f in usable]),
                                        self.cfg.match_threshold, self.cfg.min_margin, unique=True)
                       if usable and len(gallery) else [])
        names = self.db.student_names()
        recs = []
        for face in faces:
            if face.embedding is None:
                recs.append(Recognition(face, None, None, 0.0, note="too small"))
                continue
            m = next(matches, None)
            if m is None:   # empty gallery
                recs.append(Recognition(face, None, None, 0.0))
            else:
                recs.append(Recognition(face, m.student_id, names.get(m.student_id),
                                        m.score, m.best_candidate))
        return img, recs

    def _save_crop(self, img: np.ndarray, face, path: Path) -> Optional[str]:
        from .imaging import crop_box, save_image
        try:
            return str(save_image(path, crop_box(img, face.box)))
        except Exception:
            return None

    def _mark(self, session: dict, img: np.ndarray, rec: Recognition, seen_at: datetime) -> None:
        sid = int(session["session_id"])
        status = self.status_for(session, seen_at)
        is_new, stored = self.db.mark_attendance(sid, rec.student_id, status, seen_at, rec.score)
        rec.status, rec.newly_marked = stored, is_new
        if is_new and self.cfg.save_snapshots:
            path = self.cfg.snapshots_dir / f"session_{sid}" / f"{_safe(rec.student_id)}.jpg"
            saved = self._save_crop(img, rec.face, path)
            if saved:
                self.db.set_snapshot(sid, rec.student_id, saved)

    def _log_unknown(self, session_id: int, img: np.ndarray, rec: Recognition, seen_at: datetime) -> None:
        n = self.db.count_unknown(session_id) + 1
        if n > self.cfg.max_unknown_per_session:
            return
        path = None
        if self.cfg.save_unknown_faces:
            path = self._save_crop(img, rec.face, self.cfg.unknown_dir / f"session_{session_id}"
                                   / f"unknown_{n:03d}_{seen_at:%H%M%S}.jpg")
        self.db.log_unknown(session_id, seen_at, rec.score, rec.best_guess, path)

    def mark_from_image(self, session_id: int, image, seen_at: Optional[datetime] = None,
                        annotate: bool = True) -> MarkResult:
        """GROUP mode: recognise everyone in one photo and mark them present/late."""
        session = self._session(session_id)
        seen_at = self._time(seen_at) if seen_at else self.now()
        img, recs = self.recognize(image)
        newly = []
        for rec in recs:
            if rec.is_known:
                self._mark(session, img, rec, seen_at)
                if rec.newly_marked:
                    newly.append(rec.student_id)
            elif rec.note is None:
                self._log_unknown(int(session_id), img, rec, seen_at)
        annotated = None
        if annotate:
            from .visualize import annotate as draw
            annotated = draw(img, recs)
        return MarkResult(int(session_id), recs, newly, annotated)

    def check_in(self, session_id: int, image, seen_at: Optional[datetime] = None,
                 annotate: bool = True) -> CheckInResult:
        """Single-person mode (kiosk / door camera / one student at a time).

        Only the largest - i.e. closest - face is recognised and marked; anyone else in
        the background is ignored. Use ``mark_from_image`` for group photos."""
        session = self._session(session_id)
        seen_at = self._time(seen_at) if seen_at else self.now()
        img, rec, others = self.recognize_closest(image)
        if rec is None:
            outcome = "no_face"
        elif rec.note:
            outcome = "too_small"
        elif rec.is_known:
            self._mark(session, img, rec, seen_at)
            outcome = "marked" if rec.newly_marked else "already_marked"
        else:
            self._log_unknown(int(session_id), img, rec, seen_at)
            outcome = "unknown"

        first_seen = None
        if rec is not None and rec.is_known:
            mark = self.db.get_mark(int(session_id), rec.student_id)
            first_seen = mark["first_seen"] if mark else None
        annotated = None
        if annotate:
            from .visualize import annotate as draw
            annotated = draw(img, ([rec] if rec else []) + others)
        faces_found = len(others) + (1 if rec is not None else 0)
        return CheckInResult(int(session_id), outcome, faces_found, rec, first_seen, seen_at, annotated)

    def recognize_closest(self, image) -> Tuple[np.ndarray, Optional[Recognition], List[Recognition]]:
        """Single-mode recognition: only the largest (closest) face is identified.
        Returns (image, main face or None, other faces marked 'ignored'). Nothing is written."""
        img = self._load(image)
        with self._lock:
            faces = self.engine.detect(img)
            main = max(faces, key=lambda f: f.area) if faces else None
            if main is not None and main.size >= self.cfg.min_face_size:
                main.embedding = self.engine.embed(img, main)
        others = [Recognition(f, None, None, 0.0, note="ignored") for f in faces if f is not main]
        if main is None:
            return img, None, others
        if main.embedding is None:
            return img, Recognition(main, None, None, 0.0, note="too small"), others
        gallery = self.gallery
        m = (gallery.identify(main.embedding[None, :], self.cfg.match_threshold,
                              self.cfg.min_margin)[0] if len(gallery) else None)
        if m is not None and m.student_id:
            rec = Recognition(main, m.student_id, self.db.student_names().get(m.student_id),
                              m.score, m.best_candidate)
        else:
            rec = Recognition(main, None, None, m.score if m else 0.0, m.best_candidate if m else None)
        return img, rec, others

    def mark_from_video(self, session_id: int, video: Union[str, Path, int],
                        video_start: Optional[TimeLike] = None, frame_step: Optional[int] = None,
                        min_hits: Optional[int] = None, output_path: Optional[Union[str, Path]] = None,
                        max_frames: Optional[int] = None) -> VideoResult:
        """Process a video (file path or camera index). A student is marked only after being
        recognised in ``min_hits`` analysed frames (temporal voting); the recorded time is the
        first sighting = ``video_start`` + offset in the video."""
        import cv2
        from .visualize import annotate as draw

        session = self._session(session_id)
        start = self._time(video_start) if video_start else self._time(session["start_time"])
        step = max(1, frame_step or self.cfg.video_frame_step)
        need = max(1, min_hits or self.cfg.video_min_hits)

        cap = cv2.VideoCapture(video if isinstance(video, int) else str(video))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 0 and fps == fps else 25.0
        names = self.db.student_names()

        hits: Counter = Counter()
        first_t: Dict[str, float] = {}
        best: Dict[str, float] = {}
        marked: Dict[str, dict] = {}
        writer = None
        last_unknown_t = -1e9
        idx = analyzed = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or (max_frames is not None and idx >= max_frames):
                    break
                if idx % step == 0:
                    t = idx / fps
                    img, recs = self.recognize(frame)
                    analyzed += 1
                    for rec in recs:
                        if rec.is_known:
                            sid = rec.student_id
                            hits[sid] += 1
                            first_t.setdefault(sid, t)
                            best[sid] = max(best.get(sid, -1.0), rec.score)
                            if sid not in marked and hits[sid] >= need:
                                rec.score = best[sid]
                                self._mark(session, img, rec, start + timedelta(seconds=first_t[sid]))
                                marked[sid] = {"student_id": sid, "name": names.get(sid, sid),
                                               "status": rec.status, "video_time_s": first_t[sid],
                                               "confidence": best[sid], "new": rec.newly_marked}
                            elif sid in marked:
                                rec.status = marked[sid]["status"]
                        elif rec.note is None and t - last_unknown_t >= self.cfg.video_unknown_interval_s:
                            self._log_unknown(int(session_id), img, rec, start + timedelta(seconds=t))
                            last_unknown_t = t
                    if output_path is not None:
                        out = draw(img, recs)
                        if writer is None:
                            writer = _open_writer(output_path, fps / step, out.shape[1], out.shape[0])
                        writer.write(out)
                idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
        return VideoResult(int(session_id), idx, analyzed, marked, dict(hits),
                           Path(output_path) if output_path is not None else None)

    # ----------------------------------------------------------------- reports
    def session_roster(self, session_id: int) -> List[dict]:
        """Every enrolled student with status present / late / absent for one session."""
        self._session(session_id)
        marks = {r["student_id"]: r for r in self.db.get_attendance(session_id)}
        order = {"present": 0, "late": 1, "absent": 2}
        rows = []
        for s in self.db.list_students():
            a = marks.get(s["student_id"])
            rows.append({
                "student_id": s["student_id"], "name": s["name"],
                "status": a["status"] if a else "absent",
                "first_seen": a["first_seen"] if a else "",
                "confidence": round(a["confidence"], 3) if a else None,
                "sightings": a["sightings"] if a else 0,
                "snapshot": (a["snapshot"] or "") if a else "",
            })
        rows.sort(key=lambda r: (order[r["status"]], r["student_id"]))
        return rows

    def course_stats(self, course: str) -> List[dict]:
        """Per-student attendance percentage across all sessions of a course."""
        n_sessions = len(self.db.list_sessions(course))
        per: Dict[str, Counter] = {}
        for a in self.db.course_attendance(course):
            per.setdefault(a["student_id"], Counter())[a["status"]] += 1
        rows = []
        for s in self.db.list_students():
            c = per.get(s["student_id"], Counter())
            attended = c["present"] + c["late"]
            rows.append({
                "student_id": s["student_id"], "name": s["name"], "sessions": n_sessions,
                "present": c["present"], "late": c["late"], "absent": n_sessions - attended,
                "attendance_pct": round(100.0 * attended / n_sessions, 1) if n_sessions else 0.0,
            })
        return rows


def _open_writer(path: Union[str, Path], fps: float, width: int, height: int):
    import cv2
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if path.suffix.lower() == ".avi" else "mp4v"))
    writer = cv2.VideoWriter(str(path), fourcc, max(1.0, fps), (width, height))
    if not writer.isOpened():
        raise ValueError(f"Cannot write video: {path}")
    return writer
