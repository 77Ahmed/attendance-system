"""End-to-end computer-vision tests on real faces (LFW). Designed for Google Colab.

Needs: opencv-python >= 4.8, internet (models ~37 MB + LFW ~233 MB, cached after first run).
    python -m pytest tests/test_pipeline.py -v -s
"""
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from smart_attendance import AttendanceSystem, Config, demo_data, reports  # noqa: E402
from smart_attendance.face_engine import FaceEngine  # noqa: E402

MODELS_DIR = Path(os.environ.get("SMART_ATTENDANCE_MODELS",
                                 Path.home() / ".cache" / "smart_attendance" / "models"))
N_ENROLL = 20        # enrolled identities
N_STRANGERS = 15     # identities never enrolled
ENROLL_IMGS = 4      # photos used for enrollment
PROBE_IMGS = 4       # unseen photos used for testing


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="session")
def lfw():
    try:
        root = demo_data.get_lfw_root()
    except Exception as exc:
        pytest.skip(f"LFW dataset unavailable: {exc}")
    people = demo_data.people_with_min_images(root, ENROLL_IMGS + PROBE_IMGS + 2)
    if len(people) < N_ENROLL + N_STRANGERS:
        pytest.skip("not enough LFW identities")
    names = sorted(people)
    return {"people": people,
            "enrolled": names[:N_ENROLL],
            "strangers": names[N_ENROLL:N_ENROLL + N_STRANGERS]}


@pytest.fixture(scope="session")
def engine():
    return FaceEngine(Config(models_dir=MODELS_DIR))


@pytest.fixture(scope="session")
def enrolled(tmp_path_factory, engine, lfw):
    cfg = Config(data_dir=tmp_path_factory.mktemp("attendance"), models_dir=MODELS_DIR)
    system = AttendanceSystem(cfg, engine=engine)
    ids = {}
    for i, name in enumerate(lfw["enrolled"]):
        sid = f"S{i + 1:03d}"
        rep = system.enroll(sid, name.replace("_", " "), lfw["people"][name][:ENROLL_IMGS])
        print(rep.summary())
        ids[name] = sid
    return system, ids


def probes(lfw, name):
    return lfw["people"][name][ENROLL_IMGS:ENROLL_IMGS + PROBE_IMGS]


# --------------------------------------------------------------------- tests
def test_models_load_and_detect_portraits(engine, lfw):
    paths = [lfw["people"][n][0] for n in lfw["enrolled"][:10]]
    found = [len(engine.detect(cv2.imread(str(p)))) >= 1 for p in paths]
    print(f"\nportraits with a face: {sum(found)}/{len(found)}")
    assert sum(found) >= 9


def test_embeddings_are_normalized_and_discriminative(engine, lfw):
    def emb(path):
        img = cv2.imread(str(path))
        face = max(engine.detect(img), key=lambda f: f.area)
        return engine.embed(img, face)

    a, b = lfw["enrolled"][0], lfw["enrolled"][1]
    a1, a2, b1 = emb(lfw["people"][a][0]), emb(lfw["people"][a][1]), emb(lfw["people"][b][0])
    assert a1.shape == (128,) and abs(np.linalg.norm(a1) - 1) < 1e-3
    same, diff = float(a1 @ a2), float(a1 @ b1)
    print(f"\nsame-person sim {same:.3f} | different-person sim {diff:.3f}")
    assert same > diff and same > 0.3


def test_enrollment(enrolled, lfw):
    system, ids = enrolled
    students = {s["student_id"]: s for s in system.students()}
    assert len(students) == N_ENROLL
    assert all(s["n_photos"] >= ENROLL_IMGS - 1 for s in students.values())


def test_closed_set_identification_accuracy(enrolled, lfw):
    system, ids = enrolled
    correct = total = 0
    for name in lfw["enrolled"]:
        for path in probes(lfw, name):
            _, recs = system.recognize(str(path))
            if not recs:
                total += 1
                continue
            main = max(recs, key=lambda r: r.face.area)
            correct += main.student_id == ids[name]
            total += 1
    acc = correct / total
    print(f"\nclosed-set identification: {correct}/{total} = {acc:.1%}")
    assert acc >= 0.85


def test_open_set_rejects_strangers(enrolled, lfw):
    system, _ = enrolled
    accepted = total = 0
    for name in lfw["strangers"]:
        for path in lfw["people"][name][:2]:
            _, recs = system.recognize(str(path))
            if recs:
                main = max(recs, key=lambda r: r.face.area)
                accepted += main.student_id is not None
            total += 1
    far = accepted / total
    print(f"\nstranger false-accept rate: {accepted}/{total} = {far:.1%}")
    assert far <= 0.15


def test_group_photo_attendance(enrolled, lfw):
    system, ids = enrolled
    present = lfw["enrolled"][:6]
    strangers = lfw["strangers"][:3]
    photo = demo_data.make_group_photo([probes(lfw, n)[0] for n in present] +
                                       [lfw["people"][n][0] for n in strangers], cols=3)
    session = system.start_session("GROUP-TEST")
    res = system.mark_from_image(session, photo)
    print("\n" + res.summary())
    expected = {ids[n] for n in present}
    marked = set(res.newly_marked)
    assert len(marked & expected) >= 5, f"found {marked & expected}"
    assert len(marked - expected) <= 1, f"wrong marks {marked - expected}"
    assert res.annotated is not None and res.annotated.shape == photo.shape
    assert len(res.unknown) >= 2
    snaps = [r["snapshot"] for r in system.db.get_attendance(session)]
    assert all(s and Path(s).exists() for s in snaps)


def test_single_check_in(enrolled, lfw):
    system, ids = enrolled
    main, behind = lfw["enrolled"][15], lfw["enrolled"][16]
    stranger = lfw["strangers"][4]
    session = system.start_session("SINGLE-TEST")

    # student close to the camera + an enrolled classmate in the background
    r1 = system.check_in(session, demo_data.make_kiosk_photo(probes(lfw, main)[0],
                                                             background=[probes(lfw, behind)[0]]))
    print("\n" + r1.message)
    assert r1.outcome == "marked" and r1.student_id == ids[main]
    assert r1.faces_found == 2
    assert system.db.get_mark(session, ids[behind]) is None       # background person ignored
    assert r1.annotated is not None

    r2 = system.check_in(session, demo_data.make_kiosk_photo(probes(lfw, main)[1]))
    print(r2.message)
    assert r2.outcome == "already_marked" and r2.student_id == ids[main]

    r3 = system.check_in(session, demo_data.make_kiosk_photo(lfw["people"][stranger][0]))
    print(r3.message)
    assert r3.outcome == "unknown"

    r4 = system.check_in(session, np.full((480, 640, 3), 200, np.uint8))
    assert r4.outcome == "no_face"
    assert [r["student_id"] for r in system.db.get_attendance(session)] == [ids[main]]


def test_duplicate_marks_and_late_status(enrolled, lfw):
    system, ids = enrolled
    names = lfw["enrolled"][6:9]
    photo = demo_data.make_group_photo([probes(lfw, n)[1] for n in names], cols=3)
    start = datetime.now() - timedelta(hours=1)
    session = system.start_session("LATE-TEST", start_time=start, late_after_minutes=10)
    first = system.mark_from_image(session, photo)
    second = system.mark_from_image(session, photo)
    assert first.newly_marked and second.newly_marked == []
    rows = system.db.get_attendance(session)
    assert rows and all(r["status"] == "late" for r in rows)
    assert all(r["sightings"] == 2 for r in rows)


def test_video_attendance_with_temporal_voting(enrolled, lfw, tmp_path):
    system, ids = enrolled
    a, b, c = lfw["enrolled"][9:12]
    stranger = lfw["strangers"][3]
    P = lambda n, k=2: probes(lfw, n)[k]  # noqa: E731
    video = demo_data.make_demo_video(
        [[P(a), P(b)], [P(c), lfw["people"][stranger][0]], [P(a), P(c)]],
        tmp_path / "class.avi", seconds_per_scene=2.0, fps=10)
    start = datetime(2026, 12, 5, 9, 0)
    session = system.start_session("VIDEO-TEST", start_time=start, late_after_minutes=10)
    res = system.mark_from_video(session, video, video_start=start + timedelta(minutes=15),
                                 frame_step=2, min_hits=3, output_path=tmp_path / "out.avi")
    print("\n" + res.summary())
    assert res.frames_total == 60 and res.frames_analyzed == 30
    assert {ids[a], ids[b], ids[c]} <= set(res.marked)
    assert set(res.marked) <= {ids[a], ids[b], ids[c]}
    assert all(m["status"] == "late" for m in res.marked.values())
    assert (tmp_path / "out.avi").stat().st_size > 0


def test_enroll_folder(engine, lfw, tmp_path):
    """dataset/<ID>_<Name>/*.jpg; Colab's hidden .ipynb_checkpoints folders are ignored."""
    import shutil
    root = tmp_path / "dataset"
    names = lfw["strangers"][5:7]
    for i, n in enumerate(names):
        person = root / f"S90{i + 1}_{n}"
        person.mkdir(parents=True)
        for p in lfw["people"][n][:3]:
            shutil.copy(p, person / p.name)
        (person / ".ipynb_checkpoints").mkdir()
    (root / ".ipynb_checkpoints").mkdir()
    system = AttendanceSystem(Config(data_dir=tmp_path / "db", models_dir=MODELS_DIR), engine=engine)
    reps = system.enroll_folder(root)
    for r in reps:
        print(r.summary())
    assert [r.student_id for r in reps] == ["S901", "S902"]
    assert all(r.accepted == 3 and not r.rejected for r in reps)
    assert system.db.get_student("S901")["name"] == names[0].replace("_", " ")


def test_reports_and_csv(enrolled, lfw, tmp_path):
    system, ids = enrolled
    names = lfw["enrolled"][12:15]
    photo = demo_data.make_group_photo([probes(lfw, n)[0] for n in names], cols=3)
    session = system.start_session("REPORT-TEST")
    system.mark_from_image(session, photo)
    table = reports.session_table(system, session)
    summary = reports.session_summary(system, session)
    print("\n", summary)
    assert len(table) == N_ENROLL
    assert summary["absent"] == N_ENROLL - summary["present"] - summary["late"]
    assert summary["present"] + summary["late"] >= 2
    csv_path = reports.export_session_csv(system, session, tmp_path / "s.csv")
    assert csv_path.read_text(encoding="utf-8").count("\n") == N_ENROLL + 1
    course = reports.course_summary(system, "REPORT-TEST")
    assert set(course.columns) >= {"student_id", "attendance_pct"}
