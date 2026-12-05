"""Logic tests - numpy + sqlite only (no OpenCV, no network).

Run with pytest:   python -m pytest tests/test_core.py -v
Run without it:    python tests/test_core.py
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from smart_attendance import AttendanceSystem, Config, parse_person_folder  # noqa: E402
from smart_attendance.database import AttendanceDB  # noqa: E402
from smart_attendance.matcher import FaceGallery, normalize  # noqa: E402

RNG = np.random.default_rng(42)
DIM = 128


def identity():
    return normalize(RNG.normal(size=DIM))


def photo_of(base, noise=0.04):
    """Another 'photo' of the same person: the identity vector plus noise (cos ~ 0.9)."""
    return normalize(base + RNG.normal(scale=noise, size=DIM))


# ------------------------------------------------------------- fake engine
class FakeFace:
    def __init__(self, emb, size=100):
        self.raw = np.array([10, 10, size, size] + [0] * 10 + [0.99], dtype=np.float32)
        self._emb = emb
        self.embedding = None

    @property
    def box(self):
        return tuple(int(v) for v in self.raw[:4])

    @property
    def size(self):
        return int(min(self.raw[2], self.raw[3]))

    @property
    def area(self):
        return float(self.raw[2] * self.raw[3])


class FakeEngine:
    """Images are tiny arrays whose pixel value is a key into registered 'scenes'."""

    def __init__(self):
        self.scenes = {}

    def scene(self, faces):
        """faces: list of (embedding, size). Returns a fake image."""
        key = len(self.scenes) + 1
        self.scenes[key] = faces
        return np.full((8, 8, 3), key, np.uint8)

    def detect(self, img):
        return [FakeFace(e, s) for e, s in self.scenes[int(img[0, 0, 0])]]

    def embed(self, img, face):
        return face._emb

    def analyze(self, img):
        faces = self.detect(img)
        for f in faces:
            if f.size >= 32:
                f.embedding = f._emb
        return faces


def make_system(tmp_path):
    cfg = Config(data_dir=tmp_path, save_snapshots=False, save_unknown_faces=False)
    return AttendanceSystem(cfg, engine=FakeEngine())


# ------------------------------------------------------------------- tests
def test_parse_person_folder():
    assert parse_person_folder("S001_Ali_Khan") == ("S001", "Ali Khan")
    assert parse_person_folder("2023-CS-17_Sara Ahmed") == ("2023-CS-17", "Sara Ahmed")
    assert parse_person_folder("Ali_Khan") == ("Ali_Khan", "Ali Khan")


def test_gallery_identifies_and_rejects():
    ids = {f"S{i}": identity() for i in range(5)}
    gallery = FaceGallery([(sid, photo_of(v)) for sid, v in ids.items() for _ in range(3)])
    assert len(gallery) == 5 and gallery.n_embeddings == 15
    probes = np.stack([photo_of(ids["S3"]), photo_of(ids["S0"]), identity()])
    m = gallery.identify(probes, threshold=0.4)
    assert m[0].student_id == "S3" and m[0].score > 0.7
    assert m[1].student_id == "S0"
    assert m[2].student_id is None and m[2].score < 0.4      # stranger


def test_gallery_score_is_max_over_student_embeddings():
    a = identity()
    gallery = FaceGallery([("A", a), ("A", identity()), ("B", identity())])
    s = gallery.scores(a[None, :])
    assert s.shape == (1, 2)
    assert abs(s[0, gallery.labels.index("A")] - 1.0) < 1e-5


def test_gallery_unique_assignment():
    a, b = identity(), identity()
    gallery = FaceGallery([("A", a), ("B", b)])
    probes = np.stack([photo_of(a, 0.02), photo_of(a, 0.06), photo_of(b)])
    unique = gallery.identify(probes, threshold=0.4, unique=True)
    assert [m.student_id for m in unique] == ["A", None, "B"]     # weaker 'A' face loses
    loose = gallery.identify(probes, threshold=0.4, unique=False)
    assert [m.student_id for m in loose] == ["A", "A", "B"]


def test_gallery_margin_rejects_ambiguous():
    a = identity()
    twin = normalize(a + RNG.normal(scale=0.01, size=DIM))
    gallery = FaceGallery([("A", a), ("TWIN", twin)])
    probe = photo_of(a)[None, :]
    assert gallery.identify(probe, 0.4, min_margin=0.0)[0].student_id is not None
    assert gallery.identify(probe, 0.4, min_margin=0.2)[0].student_id is None


def test_empty_gallery():
    m = FaceGallery().identify(identity()[None, :], 0.4)
    assert m[0].student_id is None


def test_database_roundtrip_and_cascade(tmp_path):
    db = AttendanceDB(tmp_path / "t.db")
    db.upsert_student("S1", "Ali")
    db.upsert_student("S1", "Ali Khan")                     # upsert renames
    v = identity()
    db.add_embedding("S1", v, "a.jpg")
    db.add_embedding("S1", v, "b.jpg")
    assert db.get_student("S1")["name"] == "Ali Khan"
    assert db.list_students()[0]["n_photos"] == 2
    sid, vec = db.all_embeddings()[0]
    assert sid == "S1" and np.allclose(vec, v)
    session = db.create_session("CS101", datetime.now(), 10)
    assert db.mark_attendance(session, "S1", "present", datetime.now(), 0.8) == (True, "present")
    assert db.delete_student("S1")
    assert db.all_embeddings() == [] and db.get_attendance(session) == []
    db.close()


def test_enroll_quality_checks(tmp_path):
    system = make_system(tmp_path)
    eng = system.engine
    ali = identity()
    imgs = [eng.scene([(photo_of(ali), 120)]) for _ in range(3)]
    imgs.append(eng.scene([]))                                     # no face
    imgs.append(eng.scene([(photo_of(ali), 20)]))                  # too small
    imgs.append(eng.scene([(photo_of(ali), 120), (identity(), 40)]))  # 2 faces -> largest
    rep = system.enroll("S001", "Ali", imgs)
    assert rep.accepted == 4
    reasons = " ".join(why for _, why in rep.rejected)
    assert "no face" in reasons and "too small" in reasons
    assert any("2 faces" in w for w in rep.warnings)
    # enrolling Ali's face again under another ID raises a duplicate warning
    rep2 = system.enroll("S002", "Impostor", [eng.scene([(photo_of(ali), 120)])])
    assert any("S001" in w for w in rep2.warnings)
    # a student with no usable photo is not created
    rep3 = system.enroll("S003", "Nobody", [eng.scene([])])
    assert not rep3.ok and system.db.get_student("S003") is None


def test_marking_dedupe_late_and_unknown(tmp_path):
    system = make_system(tmp_path)
    eng = system.engine
    people = {sid: identity() for sid in ("S1", "S2", "S3")}
    for sid, v in people.items():
        assert system.enroll(sid, f"Name {sid}", [eng.scene([(photo_of(v), 120)]) for _ in range(3)]).ok

    start = datetime(2026, 12, 5, 9, 0)
    session = system.start_session("CS101", start_time=start, late_after_minutes=10)
    stranger = identity()
    class_photo = eng.scene([(photo_of(people["S1"]), 100), (photo_of(people["S2"]), 90),
                             (stranger, 95), (photo_of(people["S3"]), 20)])   # S3 too small
    res = system.mark_from_image(session, class_photo, seen_at=start + timedelta(minutes=3),
                                 annotate=False)
    assert sorted(res.newly_marked) == ["S1", "S2"]
    assert len(res.unknown) == 1
    assert sum(r.note == "too small" for r in res.recognitions) == 1
    assert all(r.status == "present" for r in res.known)
    assert system.db.count_unknown(session) == 1

    # second photo 25 min later: S1 already marked (no duplicate), S3 now visible -> late
    later = eng.scene([(photo_of(people["S1"]), 100), (photo_of(people["S3"]), 110)])
    res2 = system.mark_from_image(session, later, seen_at=start + timedelta(minutes=25),
                                  annotate=False)
    assert res2.newly_marked == ["S3"]
    statuses = {r.student_id: r.status for r in res2.known}
    assert statuses == {"S1": "present", "S3": "late"}           # S1 keeps first status
    rows = {r["student_id"]: r for r in system.db.get_attendance(session)}
    assert rows["S1"]["sightings"] == 2


def test_single_check_in(tmp_path):
    system = make_system(tmp_path)
    eng = system.engine
    people = {sid: identity() for sid in ("S1", "S2")}
    for sid, v in people.items():
        system.enroll(sid, f"Name {sid}", [eng.scene([(photo_of(v), 120)]) for _ in range(3)])
    start = datetime(2026, 12, 5, 9, 0)
    session = system.start_session("KIOSK", start_time=start, late_after_minutes=10)
    t = start + timedelta(minutes=2)

    # S1 close to the camera, S2 small in the background -> only S1 is marked
    r = system.check_in(session, eng.scene([(photo_of(people["S2"]), 50), (photo_of(people["S1"]), 150)]),
                        seen_at=t, annotate=False)
    assert (r.outcome, r.student_id, r.status, r.faces_found) == ("marked", "S1", "present", 2)
    assert system.db.get_mark(session, "S2") is None
    assert "only the closest" in r.message and r.ok

    # same student again later -> already marked, keeps first time + status
    r = system.check_in(session, eng.scene([(photo_of(people["S1"]), 150)]),
                        seen_at=t + timedelta(minutes=30), annotate=False)
    assert r.outcome == "already_marked" and r.status == "present" and "09:02:00" in r.message

    # S2 arrives after the grace period -> late
    r = system.check_in(session, eng.scene([(photo_of(people["S2"]), 150)]),
                        seen_at=start + timedelta(minutes=20), annotate=False)
    assert r.outcome == "marked" and r.status == "late"

    # stranger, empty frame, tiny face
    r = system.check_in(session, eng.scene([(identity(), 150)]), seen_at=t, annotate=False)
    assert r.outcome == "unknown" and r.student_id is None and not r.ok
    assert system.db.count_unknown(session) == 1
    assert system.check_in(session, eng.scene([]), annotate=False).outcome == "no_face"
    assert system.check_in(session, eng.scene([(photo_of(people["S1"]), 20)]),
                           annotate=False).outcome == "too_small"
    assert len(system.db.get_attendance(session)) == 2


def test_live_tracker_single_mode(tmp_path):
    from smart_attendance.live import LiveTracker
    system = make_system(tmp_path)
    eng = system.engine
    ali, sara = identity(), identity()
    system.enroll("S1", "Ali", [eng.scene([(photo_of(ali), 120)]) for _ in range(2)])
    system.enroll("S2", "Sara", [eng.scene([(photo_of(sara), 120)]) for _ in range(2)])
    start = datetime(2026, 12, 5, 9, 0)
    session = system.start_session("LIVE", start_time=start, late_after_minutes=10)
    tracker = LiveTracker(system, session, mode="single", min_hits=3)
    t = start + timedelta(minutes=1)

    def frame(*faces):
        return eng.scene(list(faces))

    # Ali close to the camera, Sara small in the background: Ali confirmed on the 3rd frame
    ali_frame = lambda: frame((photo_of(ali), 150), (photo_of(sara), 40))  # noqa: E731
    assert tracker.update(ali_frame(), now=t) == [] and tracker.update(ali_frame(), now=t) == []
    ev = tracker.update(ali_frame(), now=t)
    assert [(e.kind, e.student_id, e.status) for e in ev] == [("marked", "S1", "present")]
    assert tracker.update(ali_frame(), now=t) == []                   # marked once per run
    assert system.db.get_mark(session, "S2") is None                  # background ignored

    # losing the face resets the streak; Sara arrives after the grace period -> late
    later = start + timedelta(minutes=15)
    sara_frame = lambda: frame((photo_of(sara), 150))  # noqa: E731
    tracker.update(sara_frame(), now=later)
    tracker.update(sara_frame(), now=later)
    tracker.update(frame(), now=later)                                # nobody in view
    assert tracker.update(sara_frame(), now=later) == []
    tracker.update(sara_frame(), now=later)
    ev = tracker.update(sara_frame(), now=later)
    assert [(e.kind, e.student_id, e.status) for e in ev] == [("marked", "S2", "late")]

    # stranger: one 'unknown' event after 3 frames, logged once within the interval
    stranger = identity()
    batches = [tracker.update(frame((stranger, 150)), now=later) for _ in range(4)]
    assert [e.kind for b in batches for e in b] == ["unknown"]
    assert system.db.count_unknown(session) == 1
    rows = {r["student_id"]: r["sightings"] for r in system.db.get_attendance(session)}
    assert rows == {"S1": 1, "S2": 1}
    assert "Ali (present)" in tracker.summary() and "Sara (late)" in tracker.summary()


def test_live_tracker_group_mode(tmp_path):
    from smart_attendance.live import LiveTracker
    system = make_system(tmp_path)
    eng = system.engine
    people = {sid: identity() for sid in ("S1", "S2", "S3")}
    for sid, v in people.items():
        system.enroll(sid, sid, [eng.scene([(photo_of(v), 120)])])
    session = system.start_session("LIVE-GROUP")
    tracker = LiveTracker(system, session, mode="group", min_hits=3)
    for ids in (["S1", "S2"], ["S1", "S2", "S3"], ["S1"], ["S1", "S2"]):
        tracker.update(eng.scene([(photo_of(people[s]), 100) for s in ids]))
    # S1 seen 4x, S2 3x within the window -> marked; S3 seen once -> not marked
    assert [e.student_id for e in tracker.events] == ["S1", "S2"]
    assert set(tracker.marked) == {"S1", "S2"}
    tracker.update(eng.scene([(identity(), 100)]))                    # stranger: logged, no banner
    assert system.db.count_unknown(session) == 1 and len(tracker.events) == 2


def test_roster_and_course_stats(tmp_path):
    system = make_system(tmp_path)
    eng = system.engine
    people = {sid: identity() for sid in ("S1", "S2", "S3", "S4")}
    for sid, v in people.items():
        system.enroll(sid, sid, [eng.scene([(photo_of(v), 120)])])
    t0 = datetime(2026, 12, 1, 9, 0)
    s1 = system.start_session("CV", start_time=t0, late_after_minutes=5)
    s2 = system.start_session("CV", start_time=t0 + timedelta(days=1), late_after_minutes=5)
    system.mark_from_image(s1, eng.scene([(photo_of(people["S1"]), 100), (photo_of(people["S2"]), 100)]),
                           seen_at=t0 + timedelta(minutes=1), annotate=False)
    system.mark_from_image(s2, eng.scene([(photo_of(people["S1"]), 100)]),
                           seen_at=t0 + timedelta(days=1, minutes=30), annotate=False)

    roster = system.session_roster(s1)
    assert [r["status"] for r in roster] == ["present", "present", "absent", "absent"]
    stats = {r["student_id"]: r for r in system.course_stats("CV")}
    assert stats["S1"]["attendance_pct"] == 100.0 and stats["S1"]["late"] == 1
    assert stats["S2"]["attendance_pct"] == 50.0 and stats["S2"]["absent"] == 1
    assert stats["S4"]["attendance_pct"] == 0.0


def test_replace_photos_keeps_attendance_history(tmp_path):
    system = make_system(tmp_path)
    eng = system.engine
    old_face, new_face = identity(), identity()
    system.enroll("S1", "Ali", [eng.scene([(photo_of(old_face), 120)]) for _ in range(2)])
    session = system.start_session("CS101")
    system.mark_from_image(session, eng.scene([(photo_of(old_face), 120)]), annotate=False)
    rep = system.enroll("S1", "Ali Khan", [eng.scene([(photo_of(new_face), 120)])], replace=True)
    assert rep.ok
    assert system.db.list_students()[0]["n_photos"] == 1           # old photos replaced
    assert system.db.get_student("S1")["name"] == "Ali Khan"
    assert system.db.get_mark(session, "S1") is not None           # history kept
    later = system.start_session("CS101")
    res = system.mark_from_image(later, eng.scene([(photo_of(new_face), 120)]), annotate=False)
    assert res.newly_marked == ["S1"]


def test_session_for_day_normalizes_course(tmp_path):
    system = make_system(tmp_path)
    s1 = system.session_for_day("  CS101 ")
    assert system.session_for_day("CS101") == s1                   # no duplicate sessions
    assert system.db.get_session(s1)["course"] == "CS101"
    assert system.session_for_day("") == system.session_for_day("General")


def _skip(reason):
    try:
        import pytest
    except ImportError:
        print(f"  skipped: {reason}")
        return
    pytest.skip(reason)


def test_timezone_handling(tmp_path):
    from datetime import timezone
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo("Asia/Karachi")
    except Exception:
        return _skip("no timezone database on this machine")
    cfg = Config(data_dir=tmp_path, timezone="Asia/Karachi", save_snapshots=False,
                 save_unknown_faces=False)
    system = AttendanceSystem(cfg, engine=FakeEngine())
    utc_now = datetime.now(timezone.utc).replace(tzinfo=None)
    assert abs((system.now() - utc_now) - timedelta(hours=5)) < timedelta(seconds=5)
    # a time with a UTC offset is stored on the configured clock (Karachi = UTC+5)
    sid = system.start_session("TZ", start_time="2026-12-05T04:00:00+00:00")
    assert system.db.get_session(sid)["start_time"] == "2026-12-05T09:00:00"


def test_invalid_timezone_is_rejected(tmp_path):
    try:
        AttendanceSystem(Config(data_dir=tmp_path, timezone="Not/AZone"), engine=FakeEngine())
    except ValueError as exc:
        assert "Asia/Karachi" in str(exc)
    else:
        raise AssertionError("invalid timezone was accepted")


def test_real_use_starts_empty_and_needs_a_course_name(tmp_path):
    from smart_attendance import cli
    system = AttendanceSystem(Config(data_dir=tmp_path / "real"), engine=FakeEngine())
    assert system.students() == [] and system.db.list_sessions() == []   # nothing pre-loaded
    blank = tmp_path / "blank"
    assert cli.main(["--data-dir", str(blank), "start-session", "--course", "  "]) == 2
    assert not blank.exists()                                            # nothing was created


def test_status_boundary():
    session = {"start_time": "2026-12-05T09:00:00", "late_after_minutes": 10}
    t = datetime(2026, 12, 5, 9, 10)
    assert AttendanceSystem.status_for(session, t) == "present"
    assert AttendanceSystem.status_for(session, t + timedelta(seconds=1)) == "late"


if __name__ == "__main__":   # minimal runner when pytest is not installed
    import inspect
    import tempfile
    import traceback

    failed = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            if "tmp_path" in inspect.signature(fn).parameters:
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
                    fn(Path(d))
            else:
                fn()
            print(f"PASS  {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
