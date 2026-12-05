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

**Your data vs. the demo**
* **Real use (steps 5–9)** — your database holds **only the students you enroll**.
  Nothing is pre-loaded and nothing is ever deleted for you.
* **Demo (steps 10–15) — OFF by default.** Sample faces from the public LFW dataset, kept in a
  separate folder (`demo_attendance_data/`) that never touches your data or the web app.
  Tick `RUN_DEMO` in step 10 to see it.

**Steps:** 1 set up · 2 check environment · 3 download models · 4 unit tests ·
5 your database · 6 enroll students · 7 webcam attendance · 8 live camera window (local only) · 9 web app ·
10–15 optional demo: real-face tests → **group** photo → **single** check-in → video → reports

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
os.environ["SMART_ATTENDANCE_MODELS"] = MODELS_DIR   # shared cache for the app, tests and demo
from smart_attendance.model_zoo import ensure_all
for name, path in ensure_all(MODELS_DIR).items():
    print(f"{name:6s} {os.path.getsize(path) / 1e6:6.2f} MB  {path}")
""", form=True),
    code("""
#@title 4 · Unit tests (logic only: matching, database, attendance rules, live tracker — no photos, no data)
!"{sys.executable}" -m pytest tests/test_core.py -v
""", form=True),
    md("""
## 🏫 Your attendance system (real use)
Only the students **you** add are in here — no demo pictures or names.
Enroll in step 6 or in the web app (step 9); steps 6–8 do nothing until you fill in their fields.
"""),
    code("""
#@title 5 · Open YOUR attendance database
import pandas as pd
from IPython.display import display
from smart_attendance import AttendanceSystem, Config, reports
from smart_attendance.colab_utils import show, take_photo

DATA_DIR = "attendance_data"  #@param {type:"string"}
# Colab only: keep your students and attendance after the runtime stops (asks for Google Drive access)
USE_GOOGLE_DRIVE = False  #@param {type:"boolean"}
# Colab's clock is UTC. Put your timezone here (e.g. Asia/Karachi) so times and "late" are local.
TIMEZONE = ""  #@param {type:"string"}

if IN_COLAB and USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_DIR = os.path.join("/content/drive/MyDrive", DATA_DIR)
TIMEZONE = TIMEZONE.strip() or None
system = AttendanceSystem(Config(data_dir=DATA_DIR, timezone=TIMEZONE))
print("Data folder:", os.path.abspath(DATA_DIR))
print("Clock:", TIMEZONE or "machine clock", "| now =", system.now().strftime("%Y-%m-%d %H:%M"))
if IN_COLAB and not USE_GOOGLE_DRIVE:
    print("⚠️ Colab deletes this folder when the runtime stops - tick USE_GOOGLE_DRIVE to keep your data.")
print(f"Enrolled students: {len(system.students())}")
if system.students():
    display(pd.DataFrame(system.students()))
else:
    print("No students yet - enroll them in step 6 or in the web app (step 9).")
""", form=True),
    code("""
#@title 6 · Enroll your students — webcam photos, or a folder of photos (empty = skip)
STUDENT_ID = ""  #@param {type:"string"}
STUDENT_NAME = ""  #@param {type:"string"}
N_PHOTOS = 3  #@param {type:"integer"}
# Or a whole class at once: one sub-folder per student, e.g. my_class/S001_Ali_Khan/1.jpg, 2.jpg ...
PHOTOS_FOLDER = ""  #@param {type:"string"}

if PHOTOS_FOLDER.strip():
    for rep in system.enroll_folder(PHOTOS_FOLDER.strip()):
        print(rep.summary())
elif STUDENT_ID.strip() and STUDENT_NAME.strip():
    print("Webcam: turn your head slightly for each photo.")
    photos = [take_photo(os.path.join(DATA_DIR, "captures", f"{STUDENT_ID.strip()}_{i + 1}.jpg"))
              for i in range(N_PHOTOS)]
    print(system.enroll(STUDENT_ID.strip(), STUDENT_NAME.strip(), photos).summary())
else:
    print("Skipped: fill in STUDENT_ID + STUDENT_NAME (webcam) or PHOTOS_FOLDER, then run this cell again.")
if system.students():
    display(pd.DataFrame(system.students()))
""", form=True),
    code("""
#@title 7 · Take attendance from webcam photos — single (one by one) or group (whole class) (empty = skip)
COURSE = ""  #@param {type:"string"}
MODE = "single"  #@param ["single", "group"]
N_CAPTURES = 1  #@param {type:"integer"}

if not COURSE.strip():
    print("Skipped: type a COURSE (e.g. CS101), then run this cell again. Or use the web app (step 9).")
elif not system.students():
    print("Enroll your students first (step 6 or the web app).")
else:
    session = system.session_for_day(COURSE.strip())
    for i in range(N_CAPTURES):
        print(f"Capture {i + 1}/{N_CAPTURES} ({MODE} mode)")
        frame = take_photo(os.path.join(DATA_DIR, "captures", f"attendance_{i + 1}.jpg"))
        if MODE == "single":
            res = system.check_in(session, frame)
            print(res.message)
        else:
            res = system.mark_from_image(session, frame)
            print(res.summary())
        show(res.annotated, f"webcam - {MODE} mode", width=8)
    display(reports.session_table(system, session))
""", form=True),
    code("""
#@title 8 · LIVE camera window — real-time attendance (LOCAL only, press Q to stop) (empty = skip)
LIVE_COURSE = ""  #@param {type:"string"}
LIVE_MODE = "single"  #@param ["single", "group"]

if IN_COLAB:
    print("Live mode needs a desktop window, so it runs locally (VS Code / terminal):")
    print("    python -m smart_attendance live --course <your course> --mode single")
elif not LIVE_COURSE.strip():
    print("Skipped: type a LIVE_COURSE, then run this cell again.")
elif not system.students():
    print("Enroll your students first (step 6 or the web app).")
else:
    from smart_attendance.live import run_live
    live_session = system.session_for_day(LIVE_COURSE.strip())
    print(run_live(system, live_session, mode=LIVE_MODE))
    display(reports.session_table(system, live_session))
""", form=True),
    code("""
#@title 9 · Launch the web app on YOUR data (Colab: public *.gradio.live link · local: http://127.0.0.1:7860)
try:
    import gradio  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio"], check=True)
from app import build_app
web_app = build_app(system)       # your database only - the demo below has its own folder
web_app.launch(share=IN_COLAB, debug=False)
""", form=True),
    md("""
## 🎬 Demo with sample faces (optional — OFF by default)
Uses public LFW photos (~233 MB download, once) as pretend students. Everything goes into a
**separate** folder, `demo_attendance_data/`, which is wiped on every demo run.
Your database and the web app above never see any of it.
"""),
    code("""
#@title 10 · Turn the demo on · end-to-end tests on real faces (first run downloads LFW ~233 MB)
RUN_DEMO = False  #@param {type:"boolean"}
DEMO_DIR = "demo_attendance_data"
DEMO_COURSE = "DEMO - Computer Vision"

if RUN_DEMO:
    get_ipython().system(f'"{sys.executable}" -m pytest tests/test_pipeline.py -v -s -rs')
else:
    print("Demo is off - tick RUN_DEMO and run steps 10-15 to see it.")
""", form=True),
    code("""
#@title 11 · Demo: enroll 12 sample people from LFW (4 photos each) into the DEMO folder
if RUN_DEMO:
    import shutil
    import numpy as np
    from smart_attendance import demo_data
    if os.path.abspath(DEMO_DIR) == os.path.abspath(DATA_DIR):
        raise ValueError("DATA_DIR must not be the demo folder")
    shutil.rmtree(DEMO_DIR, ignore_errors=True)   # only the demo folder is ever wiped
    demo = AttendanceSystem(Config(data_dir=DEMO_DIR, timezone=TIMEZONE))
    lfw_root = demo_data.get_lfw_root()
    people = demo_data.people_with_min_images(lfw_root, 10)
    names = sorted(people)[:12]
    for i, name in enumerate(names):
        print(demo.enroll(f"S{i + 1:03d}", name.replace("_", " "), people[name][:4]).summary())
    display(pd.DataFrame(demo.students()))
else:
    print("Demo is off (step 10).")
""", form=True),
    code("""
#@title 12 · Demo 👥 GROUP mode: attendance from one class photo (7 students + 2 strangers)
if RUN_DEMO:
    present = names[:7]
    strangers = sorted(people)[60:62]
    class_photo = demo_data.make_group_photo(
        [people[n][5] for n in present] + [people[n][0] for n in strangers], cols=3)
    session1 = demo.start_session(DEMO_COURSE, late_after_minutes=10)
    result = demo.mark_from_image(session1, class_photo)
    print(result.summary())
    show(result.annotated, "green = present · orange = late · red = unknown")
    display(reports.session_table(demo, session1))
else:
    print("Demo is off (step 10).")
""", form=True),
    code("""
#@title 13 · Demo 🙋 SINGLE mode: students check in one at a time (kiosk / door camera)
if RUN_DEMO:
    session_single = demo.start_session("DEMO - Single check-in", late_after_minutes=10)
    queue = [
        ("student + a classmate in the background",
         demo_data.make_kiosk_photo(people[names[0]][8], background=[people[names[1]][8]])),
        ("next student", demo_data.make_kiosk_photo(people[names[2]][8])),
        ("someone not enrolled", demo_data.make_kiosk_photo(people[strangers[1]][2])),
        ("first student comes back", demo_data.make_kiosk_photo(people[names[0]][9])),
    ]
    kiosk_shots = []
    for label, frame in queue:
        r = demo.check_in(session_single, frame)
        print(f"{label:42s} -> {r.message}")
        kiosk_shots.append(r.annotated)
    show(np.vstack([np.hstack(kiosk_shots[:2]), np.hstack(kiosk_shots[2:])]),
         "single mode: only the closest face counts (grey = ignored)")
    display(reports.session_table(demo, session_single))
else:
    print("Demo is off (step 10).")
""", form=True),
    code("""
#@title 14 · Demo: attendance from a class video (temporal voting + late detection)
if RUN_DEMO:
    from datetime import timedelta
    scenes = [[people[n][6] for n in names[2:5]],
              [people[n][6] for n in names[7:10]] + [people[strangers[0]][1]],
              [people[n][7] for n in names[8:11]]]
    video = demo_data.make_demo_video(scenes, os.path.join(DEMO_DIR, "class_video.avi"),
                                      seconds_per_scene=2, fps=10)
    start = demo.now() - timedelta(minutes=20)
    session2 = demo.start_session(DEMO_COURSE, start_time=start, late_after_minutes=10)
    # recording starts 9:57 after class start -> people first seen after the 10-minute mark are late
    vres = demo.mark_from_video(session2, video, video_start=start + timedelta(minutes=9, seconds=57),
                                frame_step=2, min_hits=3,
                                output_path=os.path.join(DEMO_DIR, "class_video_annotated.avi"))
    print(vres.summary())
    cap = cv2.VideoCapture(str(vres.output_path))
    frames = []
    for i in range(vres.frames_analyzed):
        ok, f = cap.read()
        if ok and i in (5, 15, 25):
            frames.append(f)
    cap.release()
    show(np.vstack(frames), "annotated video frames (scene 1, 2, 3)")
    display(reports.session_table(demo, session2))
else:
    print("Demo is off (step 10).")
""", form=True),
    code("""
#@title 15 · Demo: reports — course summary + CSV export + CLI
if RUN_DEMO:
    display(reports.course_summary(demo, DEMO_COURSE))
    print(reports.session_summary(demo, session1))
    print("CSV:", reports.export_session_csv(demo, session1))
    print("CSV:", reports.export_course_csv(demo, DEMO_COURSE))
    print()
    get_ipython().system(f'"{sys.executable}" -m smart_attendance --data-dir "{DEMO_DIR}" '
                         f'report --course "{DEMO_COURSE}"')
else:
    print("Demo is off (step 10).")
""", form=True),
    md("""
### Notes
* **Your students**: enroll them in the web app (tab 1 · 3–5 photos each), with the webcam or a
  photo folder (step 6), or in code: `system.enroll("S001", "Ali Khan", ["1.jpg", "2.jpg", "3.jpg"])`.
* **Keep your data on Colab**: tick `USE_GOOGLE_DRIVE` in step 5 — otherwise Colab deletes it when the runtime stops.
* **Download reports**: web app ▸ *Reports* tab ▸ CSV.
* **Thresholds** live in `Config` (`match_threshold=0.40`, `late_after_minutes`, `video_min_hits` …).
  Raise `match_threshold` to reduce false matches, lower it to recognise harder photos.
* **Timezone**: Colab runs on UTC — set `TIMEZONE` in step 5 (CLI / app: `--timezone Asia/Karachi`).
* **Re-enroll a student's face** without losing attendance: `system.enroll(id, name, photos, replace=True)`.
* **The demo** (steps 10–15) only ever writes to `demo_attendance_data/`.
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
