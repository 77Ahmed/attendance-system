# 🎓 Smart Attendance System (Computer Vision)

Automatic class attendance from a **photo, video or webcam** using face recognition.

| Stage | Technology |
|---|---|
| Face detection | OpenCV **YuNet** (`cv2.FaceDetectorYN`) |
| Face recognition | OpenCV **SFace** 128-D embeddings (`cv2.FaceRecognizerSF`) |
| Matching | cosine similarity · threshold · margin · one-face-one-student |
| Storage | SQLite (`attendance_data/attendance.db`) |
| Interfaces | Gradio web app · live camera window · CLI · Python API · notebook |

# ▶️ How to run — two options

## Option 1 · Notebook on Google Colab (nothing to install)
1. Download [`Smart_Attendance_Colab.ipynb`](Smart_Attendance_Colab.ipynb) from this repo
   (it contains the whole project — no other files needed).
2. Open <https://colab.research.google.com> → **File ▸ Upload notebook** → pick it.
3. **Runtime ▸ Run all** (a CPU runtime is fine). In step 5 set `TIMEZONE`, e.g. `Asia/Karachi`
   (Colab's clock is UTC), and tick `USE_GOOGLE_DRIVE` to keep your data after Colab stops.

The notebook downloads the models, runs the unit tests, opens **your own empty database** and
launches the web app with a public link. Enroll your students there (or with the webcam in step 6).
The demo with sample faces is **off** by default: tick `RUN_DEMO` in step 10 to see it.

## Option 2 · Local — VS Code (or any editor / terminal)
Needs **Python 3.10+** and, for live mode, a webcam.

```bash
git clone https://github.com/77Ahmed/attendance-system.git
cd attendance-system
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python -m smart_attendance setup        # downloads the two face models (~37 MB, once)
```

Then use it any way you like:

| What | Command |
|---|---|
| 🌐 **Web app** (enroll, single / group / video, reports) | `python app.py` → open <http://127.0.0.1:7860> |
| 🙋 **Live camera — single check-in** (kiosk / door) | `python -m smart_attendance live --course <course> --mode single` |
| 👥 **Live camera — whole class** | `python -m smart_attendance live --course <course> --mode group` |
| 📓 **Notebook locally** | open `Smart_Attendance_Colab.ipynb` in VS Code → select the `.venv` kernel → **Run All** |
| ✅ **Tests** | `python -m pytest tests -v` |
| ⌨️ **CLI** | see [CLI](#cli) below |

**VS Code:** *File ▸ Open Folder* → the project · `Ctrl+Shift+P` → **Python: Select Interpreter** → `.venv` ·
then **Run and Debug (F5)** and pick *Web app*, *Live camera – single check-in*, *Live camera – group*,
*Download face models* or *Run all tests* (ready-made in `.vscode/launch.json`; the live camera
ones ask for the course name).

In the live window the closest student is confirmed over 3 frames, then a green banner shows
*"MARKED PRESENT: …"* (orange when late). Press **Q** or **Esc** to stop.

> Developers: after editing any `.py` file, rebuild the notebook with `python tools/build_notebook.py`.

## Your data vs. the demo
| | Real use (web app, CLI, live camera, notebook steps 5–9) | Demo (notebook steps 10–15) |
|---|---|---|
| Folder | `attendance_data/` (or your Google Drive) | `demo_attendance_data/` |
| Students | **only the ones you enroll**, nothing pre-loaded | 12 sample people from the public LFW dataset |
| Deleted automatically? | never | wiped and rebuilt on every demo run |
| Runs | always | only when you tick `RUN_DEMO` |

The two folders never mix: the web app always opens your real data. Both folders are in
`.gitignore`, so student photos are never uploaded to GitHub.

## Two attendance modes
| Mode | Use it for | API | What counts |
|---|---|---|---|
| 👥 **Group** | one class photo / classroom camera / video | `mark_from_image`, `mark_from_video`, `live --mode group` | every recognised face |
| 🙋 **Single** | kiosk, door camera, phone selfie — one student at a time | `check_in`, `live --mode single` | only the **closest (largest) face**; background people are ignored |

Single mode answers with one clear outcome: `marked` · `already_marked` · `unknown` · `no_face` · `too_small`
(e.g. *"MARKED PRESENT: Ali Khan (S001) at 09:03:12 - match 0.78"*).

## Features
- **Multi-face**: one class photo marks everyone in it.
- **Unknown detection**: strangers are labelled *Unknown*, cropped and logged for review.
- **No double-claims**: two faces in one frame can never both be the same student.
- **Once per session**: repeated sightings only increase `sightings` / confidence.
- **Late marking**: `present` vs `late` from session start + grace minutes.
- **Video temporal voting**: a student must be recognised in *N* sampled frames before being marked.
- **Enrollment checks**: rejects no-face / tiny-face photos, warns on multiple faces, inconsistent photos,
  and faces that already belong to another student (duplicate enrollment / proxy attendance).
- **Evidence**: the face crop that triggered each mark is saved under `snapshots/`.
- **Reports**: session roster (present / late / absent), course attendance %, CSV export.

## Project layout
```
smart_attendance/   the package (config, model_zoo, imaging, face_engine, matcher, database,
                    attendance, live, visualize, reports, demo_data, colab_utils, cli)
app.py              Gradio web app
tests/              test_core.py (logic, numpy only) · test_pipeline.py (real faces, LFW, temp folders)
tools/build_notebook.py   builds the notebook from the source files
.vscode/launch.json       VS Code run configurations
Smart_Attendance_Colab.ipynb   one notebook for Colab and local Jupyter / VS Code
PLAN.md             design & test plan
```

## Python API
```python
from smart_attendance import AttendanceSystem, Config, reports

system = AttendanceSystem(Config(data_dir="attendance_data", match_threshold=0.40))
print(system.enroll("S001", "Ali Khan", ["ali1.jpg", "ali2.jpg", "ali3.jpg"]).summary())
system.enroll_folder("dataset/")                  # dataset/S002_Sara_Ahmed/*.jpg ...
system.enroll("S001", "Ali Khan", ["new.jpg"], replace=True)   # new face photos, history kept

session = system.start_session("CS101", late_after_minutes=10)
result = system.mark_from_image(session, "class_photo.jpg")      # GROUP mode
print(result.summary())                           # result.annotated is the drawn image
r = system.check_in(session, "student_at_door.jpg")              # SINGLE mode
print(r.outcome, r.message)                       # 'marked' / 'already_marked' / 'unknown' ...
system.mark_from_video(session, "lecture.mp4", output_path="lecture_marked.mp4")

print(reports.session_table(system, session))     # pandas DataFrame
reports.export_session_csv(system, session)
```

## CLI
```bash
python -m smart_attendance setup                                   # download models
python -m smart_attendance enroll --folder dataset/
python -m smart_attendance start-session --course CS101 --late-after 10
python -m smart_attendance mark --session 1 --image class.jpg --out marked.jpg          # group
python -m smart_attendance check-in --session 1 --image ali.jpg sara.jpg --out-dir out/  # single
python -m smart_attendance live --course CS101 --mode single --camera 0                # live window
python -m smart_attendance mark-video --session 1 --video lecture.mp4 --out marked.mp4
python -m smart_attendance report --session 1 --csv session1.csv
python -m smart_attendance report --course CS101
python app.py                       # web app on http://127.0.0.1:7860 (--share for a public link)
python -m smart_attendance --timezone Asia/Karachi report --course CS101    # any command + timezone
```

## Tuning (`Config`)
| Field | Default | Effect |
|---|---|---|
| `match_threshold` | 0.40 | higher = fewer false matches, more *Unknown* |
| `min_margin` | 0.0 | require a gap between best and second-best student |
| `detection_score` | 0.85 | YuNet face confidence |
| `min_face_size` | 32 px | smaller faces are shown grey, not recognised |
| `late_after_minutes` | 10 | grace period |
| `timezone` | machine clock | e.g. `"Asia/Karachi"` — **set it on Colab**, whose clock is UTC (CLI / app: `--timezone`) |
| `video_frame_step` / `video_min_hits` | 5 / 3 | video sampling and voting |

## Tips for good accuracy
Enroll 3–5 photos per student (front + slight left/right, good light). Keep faces ≥ 60 px wide in
class photos (use a higher-resolution camera, or several photos for big rooms).

## Limitations
No liveness/anti-spoofing yet (a printed photo of a student could be recognised). See `PLAN.md` → future extensions.
