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
    "smart_attendance/demo.py", "smart_attendance/colab_utils.py", "smart_attendance/live.py",
    "smart_attendance/cli.py", "app.py",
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
    body = ["#@title 1. Set up (on Colab this writes the project files, on your computer it uses this folder)",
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
# Smart Attendance System

Takes class attendance with face recognition. OpenCV YuNet finds the faces, OpenCV SFace
recognises them, SQLite stores the data and a Gradio web app is used to run it.

**Where to run it**
- Google Colab: upload this file and use Runtime > Run all. Nothing to install.
- Your own computer (VS Code or Jupyter): open it from the project folder after
  `pip install -r requirements.txt`, choose that Python as the kernel and Run All.

**Steps**
1. Set up
2. Check OpenCV
3. Download the face models
4. Unit tests
5. Web app with your own data: enroll students, take attendance, reports
6. Live camera window (only on your own computer)
7. Demo with sample faces (off unless you tick it)

Your data only has the students you add. The demo uses its own folder, `demo_attendance_data`,
so it never mixes with your data.
"""),
    setup_cell(),
    code("""
#@title 2. Check OpenCV (version 4.8 or newer is needed)
import subprocess, cv2, numpy, pandas
print("OpenCV", cv2.__version__, "| numpy", numpy.__version__, "| pandas", pandas.__version__)
if tuple(int(x) for x in cv2.__version__.split(".")[:2]) < (4, 8):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "opencv-python>=4.8"], check=True)
    print("OpenCV was upgraded. Restart the runtime, then Run all again.")
else:
    print("Face detector and recogniser available:",
          hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF"))
""", form=True),
    code("""
#@title 3. Download the face models (about 37 MB, only the first time)
MODELS_DIR = "/content/models" if IN_COLAB else os.path.join(PROJECT, "models")
os.environ["SMART_ATTENDANCE_MODELS"] = MODELS_DIR
from smart_attendance.model_zoo import ensure_all
for name, path in ensure_all(MODELS_DIR).items():
    print(f"{name:6s} {os.path.getsize(path) / 1e6:6.2f} MB  {path}")
""", form=True),
    code("""
#@title 4. Unit tests
!"{sys.executable}" -m pytest tests/test_core.py -v
""", form=True),
    code("""
#@title 5. Web app with your data (Colab gives a public link, on your computer open http://127.0.0.1:7860)
from smart_attendance import AttendanceSystem, Config, reports

DATA_DIR = "attendance_data"  #@param {type:"string"}
# Colab only: save your data in Google Drive so it is still there next time
USE_GOOGLE_DRIVE = False  #@param {type:"boolean"}
# Colab runs on UTC time. Put your timezone here, for example Asia/Karachi
TIMEZONE = ""  #@param {type:"string"}

if IN_COLAB and USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_DIR = os.path.join("/content/drive/MyDrive", DATA_DIR)
TIMEZONE = TIMEZONE.strip() or None
system = AttendanceSystem(Config(data_dir=DATA_DIR, timezone=TIMEZONE))
print("Data folder:", os.path.abspath(DATA_DIR))
print("Time now:", system.now().strftime("%Y-%m-%d %H:%M"), "|", "Students:", len(system.students()))
if IN_COLAB and not USE_GOOGLE_DRIVE:
    print("Note: Colab deletes this folder when the runtime stops. Tick USE_GOOGLE_DRIVE to keep it.")

try:
    import gradio  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio"], check=True)
from app import build_app
web_app = build_app(system)
web_app.launch(share=IN_COLAB, debug=False)
""", form=True),
    code("""
#@title 6. Live camera window (only on your own computer, press Q to stop)
LIVE_COURSE = ""  #@param {type:"string"}
LIVE_MODE = "single"  #@param ["single", "group"]

if IN_COLAB:
    print("This needs a window on your own computer. There, run:")
    print("    python -m smart_attendance live --course <course name> --mode single")
elif not LIVE_COURSE.strip():
    print("Type a course name in LIVE_COURSE and run this cell again.")
elif not system.students():
    print("Enroll your students in the web app first.")
else:
    from smart_attendance.live import run_live
    live_session = system.session_for_day(LIVE_COURSE.strip())
    print(run_live(system, live_session, mode=LIVE_MODE))
    print(reports.session_table(system, live_session).to_string(index=False))
""", form=True),
    code("""
#@title 7. Demo with sample faces (first time downloads about 233 MB of sample photos)
# Runs the face tests and a demo class with 12 people from the LFW dataset.
# Everything goes into demo_attendance_data. Your data folder is not touched.
RUN_DEMO = False  #@param {type:"boolean"}

if RUN_DEMO:
    get_ipython().system(f'"{sys.executable}" -m pytest tests/test_pipeline.py -v -rs')
    from IPython.display import display
    from smart_attendance.colab_utils import show
    from smart_attendance.demo import run_demo
    demo = run_demo(timezone=TIMEZONE)
    show(demo["images"]["group_photo"], "Group photo (green present, orange late, red unknown)")
    show(demo["images"]["check_in"], "Single check-in (only the closest face counts)")
    if demo["images"]["class_video"] is not None:
        show(demo["images"]["class_video"], "Class video")
    display(reports.course_summary(demo["system"], demo["course"]))
else:
    print("Demo is off. Tick RUN_DEMO and run this cell to see it.")
""", form=True),
    md("""
### Notes
- Enroll each student with 3 to 5 photos (front, slightly left, slightly right, good light).
- To enroll a whole class from a folder (`my_class/S001_Ali_Khan/1.jpg` and so on), run
  `system.enroll_folder("my_class")` in a new cell, then reload the web app page.
- Reports can be downloaded as CSV from the Reports tab of the web app.
- If people are matched wrongly, raise `match_threshold` in `Config` (default 0.40).
  If known students are not recognised, lower it a little.
- To change a student's photos without losing their attendance:
  `system.enroll(id, name, photos, replace=True)`.
- Command line help: `python -m smart_attendance --help`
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
