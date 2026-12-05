"""Pack the project into one notebook that runs on Google Colab AND locally (Jupyter / VS Code).

    python tools/build_notebook.py        ->  Smart_Attendance_Colab.ipynb

Uses only the standard library. Re-run it after editing any source file.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Smart_Attendance_Colab.ipynb"
SOURCES = [
    "smart_attendance/__init__.py", "smart_attendance/__main__.py", "smart_attendance/config.py",
    "smart_attendance/model_zoo.py", "smart_attendance/imaging.py", "smart_attendance/face_engine.py",
    "smart_attendance/matcher.py", "smart_attendance/database.py", "smart_attendance/attendance.py",
    "smart_attendance/visualize.py", "smart_attendance/reports.py", "smart_attendance/demo_data.py",
    "smart_attendance/colab_utils.py", "smart_attendance/live.py", "smart_attendance/cli.py", "app.py",
    "tests/conftest.py", "tests/test_core.py", "tests/test_pipeline.py", "requirements.txt",
]


def _lines(text: str):
    return text.strip("\n").splitlines(keepends=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str, form: bool = False) -> dict:
    meta = {"cellView": "form"} if form else {}
    return {"cell_type": "code", "execution_count": None, "metadata": meta,
            "outputs": [], "source": _lines(text)}


def setup_cell() -> dict:
    body = ["#@title 1 · Set up (Colab: writes the project files · local Jupyter/VS Code: uses this folder)",
            "import os, sys",
            "try:",
            "    import google.colab  # noqa: F401",
            "    IN_COLAB = True",
            "except ImportError:",
            "    IN_COLAB = False",
            "",
            "FILES = {"]
    for rel in SOURCES:
        text = (ROOT / rel).read_text(encoding="utf-8")
        body.append(f"    {rel!r}: {text!r},")
    body += ["}",
             "if IN_COLAB:",
             '    PROJECT = "/content/smart_attendance_project"',
             "    for rel, text in FILES.items():",
             "        path = os.path.join(PROJECT, rel)",
             "        os.makedirs(os.path.dirname(path), exist_ok=True)",
             "        with open(path, 'w', encoding='utf-8') as fh:",
             "            fh.write(text)",
             "else:   # local: run the notebook from the cloned repo folder",
             "    PROJECT = os.path.abspath(os.getcwd())",
             "    if not os.path.isdir(os.path.join(PROJECT, 'smart_attendance')):",
             "        raise RuntimeError('Open this notebook from the project folder (the one with smart_attendance/)')",
             "os.chdir(PROJECT)",
             "if PROJECT not in sys.path:",
             "    sys.path.insert(0, PROJECT)",
             "for m in [m for m in sys.modules if m == 'app' or m.startswith('smart_attendance')]:",
             "    del sys.modules[m]   # pick up fresh code when this cell is re-run",
             'print("Running on", "Google Colab" if IN_COLAB else "this computer", "|", PROJECT)']
    return code("\n".join(body), form=True)


CELLS = [
    md("""
# 🎓 Smart Attendance System — Computer Vision

Face-recognition attendance: **OpenCV YuNet** finds faces, **OpenCV SFace** recognises them,
**SQLite** stores students / sessions / attendance, **Gradio** gives a web app.

**This notebook runs in two places**
* **Google Colab** — upload this file, `Runtime ▸ Run all` (CPU is fine). Nothing to install.
* **Locally (VS Code / Jupyter)** — open it from the cloned repo folder after
  `pip install -r requirements.txt`, pick that Python as the kernel, `Run All`.

**Steps:** 1 set up · 2 check environment · 3 download models · 4–5 tests ·
6–10 demo: enroll → **group** photo → **single** check-in → video → reports ·
11–12 your webcam · 13 live camera window (local only) · 14 web app

**Two attendance modes**
* 👥 **Group** — one class photo, everyone in it is marked (`system.mark_from_image`).
* 🙋 **Single** — one student at a time (kiosk / door camera); only the closest face counts,
  people in the background are ignored (`system.check_in`).
"""),
    setup_cell(),
    code("""
#@title 2 · Check environment (needs OpenCV >= 4.8)
import subprocess, cv2, numpy, pandas
print("OpenCV", cv2.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__)
if tuple(int(x) for x in cv2.__version__.split(".")[:2]) < (4, 8):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "opencv-python>=4.8"], check=True)
    print("⚠️ OpenCV upgraded: restart the kernel/session, then Run all again.")
else:
    print("✅ OpenCV face API available:", hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF"))
""", form=True),
    code("""
#@title 3 · Download the face models (YuNet ~230 KB + SFace ~37 MB)
MODELS_DIR = "/content/models" if IN_COLAB else os.path.join(PROJECT, "models")
os.environ["SMART_ATTENDANCE_MODELS"] = MODELS_DIR   # shared cache for tests, demo and app
from smart_attendance.model_zoo import ensure_all
for name, path in ensure_all(MODELS_DIR).items():
    print(f"{name:6s} {os.path.getsize(path) / 1e6:6.2f} MB  {path}")
""", form=True),
    md("## ✅ Tests"),
    code("""
#@title 4 · Unit tests (logic: matching, database, attendance rules, live tracker)
!"{sys.executable}" -m pytest tests/test_core.py -v
""", form=True),
    code("""
#@title 5 · End-to-end computer-vision tests on real faces (first run downloads LFW ~233 MB)
!"{sys.executable}" -m pytest tests/test_pipeline.py -v -s -rs
""", form=True),
    md("## 🎬 Demo"),
    code("""
#@title 6 · Enroll 12 people from the LFW dataset (4 photos each)
import shutil
import pandas as pd
from IPython.display import display
from smart_attendance import AttendanceSystem, Config, demo_data, reports
from smart_attendance.colab_utils import show

DATA_DIR = "attendance_data"  #@param {type:"string"}
RESET = True  #@param {type:"boolean"}
# Colab's clock is UTC. Put your timezone here (e.g. Asia/Karachi) so times and "late" are local.
TIMEZONE = ""  #@param {type:"string"}
if RESET:
    shutil.rmtree(DATA_DIR, ignore_errors=True)
system = AttendanceSystem(Config(data_dir=DATA_DIR, timezone=TIMEZONE.strip() or None))
print("Clock:", TIMEZONE or "machine clock", "| now =", system.now().strftime("%Y-%m-%d %H:%M"))

lfw_root = demo_data.get_lfw_root()
people = demo_data.people_with_min_images(lfw_root, 10)
names = sorted(people)[:12]
for i, name in enumerate(names):
    print(system.enroll(f"S{i + 1:03d}", name.replace("_", " "), people[name][:4]).summary())
display(pd.DataFrame(system.students()))
""", form=True),
    code("""
#@title 7 · 👥 GROUP mode: attendance from one class photo (7 students + 2 strangers)
present = names[:7]
strangers = sorted(people)[60:62]
class_photo = demo_data.make_group_photo(
    [people[n][5] for n in present] + [people[n][0] for n in strangers], cols=3)
COURSE = "CS101 - Computer Vision"
session1 = system.start_session(COURSE, late_after_minutes=10)
result = system.mark_from_image(session1, class_photo)
print(result.summary())
show(result.annotated, "green = present · orange = late · red = unknown")
display(reports.session_table(system, session1))
""", form=True),
    code("""
#@title 8 · 🙋 SINGLE mode: students check in one at a time (kiosk / door camera)
import numpy as np
session_single = system.start_session("CS101 - Single check-in", late_after_minutes=10)
queue = [
    ("student + a classmate in the background",
     demo_data.make_kiosk_photo(people[names[0]][8], background=[people[names[1]][8]])),
    ("next student", demo_data.make_kiosk_photo(people[names[2]][8])),
    ("someone not enrolled", demo_data.make_kiosk_photo(people[strangers[1]][2])),
    ("first student comes back", demo_data.make_kiosk_photo(people[names[0]][9])),
]
shots = []
for label, frame in queue:
    r = system.check_in(session_single, frame)
    print(f"{label:42s} -> {r.message}")
    shots.append(r.annotated)
show(np.vstack([np.hstack(shots[:2]), np.hstack(shots[2:])]),
     "single mode: only the closest face counts (grey = ignored)")
display(reports.session_table(system, session_single))
""", form=True),
    code("""
#@title 9 · Attendance from a class video (temporal voting + late detection)
import cv2
from datetime import timedelta

scenes = [[people[n][6] for n in names[2:5]],
          [people[n][6] for n in names[7:10]] + [people[strangers[0]][1]],
          [people[n][7] for n in names[8:11]]]
video = demo_data.make_demo_video(scenes, os.path.join(DATA_DIR, "class_video.avi"),
                                  seconds_per_scene=2, fps=10)
start = system.now() - timedelta(minutes=20)
session2 = system.start_session(COURSE, start_time=start, late_after_minutes=10)
# recording starts 9:57 after class start -> people first seen after the 10-minute mark are late
vres = system.mark_from_video(session2, video, video_start=start + timedelta(minutes=9, seconds=57),
                              frame_step=2, min_hits=3,
                              output_path=os.path.join(DATA_DIR, "class_video_annotated.avi"))
print(vres.summary())
cap = cv2.VideoCapture(str(vres.output_path))
frames = []
for i in range(vres.frames_analyzed):
    ok, f = cap.read()
    if ok and i in (5, 15, 25):
        frames.append(f)
cap.release()
show(np.vstack(frames), "annotated video frames (scene 1, 2, 3)")
display(reports.session_table(system, session2))
""", form=True),
    code("""
#@title 10 · Reports: course summary + CSV export
display(reports.course_summary(system, COURSE))
print(reports.session_summary(system, session1))
print("CSV:", reports.export_session_csv(system, session1))
print("CSV:", reports.export_course_csv(system, COURSE))
DOWNLOAD = False  #@param {type:"boolean"}
if DOWNLOAD and IN_COLAB:
    from google.colab import files
    files.download(str(reports.export_course_csv(system, COURSE)))
print()
!"{sys.executable}" -m smart_attendance --data-dir "{DATA_DIR}" report --course "{COURSE}"
""", form=True),
    md("""
## 📷 Your webcam (optional)
Colab: a camera preview with a **Capture** button appears below the cell.
Local: a camera window opens — press **SPACE** to capture, **ESC** to cancel.
"""),
    code("""
#@title 11 · Enroll YOURSELF (turn your head slightly for each photo)
from smart_attendance.colab_utils import take_photo
MY_ID = "S100"  #@param {type:"string"}
MY_NAME = "Your Name"  #@param {type:"string"}
N_PHOTOS = 3  #@param {type:"integer"}
shots = []
for i in range(N_PHOTOS):
    print(f"Photo {i + 1}/{N_PHOTOS}")
    shots.append(take_photo(os.path.join(DATA_DIR, f"me_{i}.jpg")))
print(system.enroll(MY_ID, MY_NAME, shots).summary())
""", form=True),
    code("""
#@title 12 · Mark attendance from webcam photos — single (one by one) or group (whole frame)
MODE = "single"  #@param ["single", "group"]
N_CAPTURES = 1  #@param {type:"integer"}
session3 = system.session_for_day("Webcam class")
for i in range(N_CAPTURES):
    print(f"Capture {i + 1}/{N_CAPTURES} ({MODE} mode)")
    frame = take_photo(os.path.join(DATA_DIR, f"live_{i}.jpg"))
    if MODE == "single":
        res = system.check_in(session3, frame)
        print(res.message)
    else:
        res = system.mark_from_image(session3, frame)
        print(res.summary())
    show(res.annotated, f"webcam - {MODE} mode", width=8)
display(reports.session_table(system, session3))
""", form=True),
    code("""
#@title 13 · LIVE camera window — real-time attendance (LOCAL only, press Q to stop)
LIVE_MODE = "single"  #@param ["single", "group"]
if IN_COLAB:
    print("Live mode needs a desktop window, so it runs locally (VS Code / terminal):")
    print("    python -m smart_attendance live --course CS101 --mode single")
else:
    from smart_attendance.live import run_live
    print(run_live(system, system.session_for_day("Live class"), mode=LIVE_MODE))
    display(reports.session_table(system, system.session_for_day("Live class")))
""", form=True),
    md("## 🌐 Web app"),
    code("""
#@title 14 · Launch the Gradio web app (Colab: public *.gradio.live link · local: http://127.0.0.1:7860)
try:
    import gradio  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio"], check=True)
from app import build_app
demo = build_app(system)          # same database as the demo above
demo.launch(share=IN_COLAB, debug=False)
""", form=True),
    md("""
### Notes
* **Your real students**: enroll them in the web app (tab 1 · 3–5 photos each), with the webcam
  (step 11), or in code: `system.enroll("S001", "Ali Khan", ["1.jpg", "2.jpg", "3.jpg"])`.
* **Thresholds** live in `Config` (`match_threshold=0.40`, `late_after_minutes`, `video_min_hits` …).
  Raise `match_threshold` to reduce false matches, lower it to recognise harder photos.
* **Timezone**: Colab runs on UTC — set `TIMEZONE` in step 6 (CLI / app: `--timezone Asia/Karachi`).
* **Re-enroll a student's face** without losing attendance: `system.enroll(id, name, photos, replace=True)`.
* **Persist data on Colab**: mount Google Drive and set `DATA_DIR` in step 6 to a Drive folder.
* **CLI**: `python -m smart_attendance --help`
"""),
]


def main() -> None:
    nb = {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {"colab": {"provenance": [], "toc_visible": True},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}},
        "cells": CELLS,
    }
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB, {len(CELLS)} cells, {len(SOURCES)} files)")


if __name__ == "__main__":
    main()
