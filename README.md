# 🎓 Smart Attendance System (Computer Vision)

Automatic class attendance from a **photo, video or webcam** using face recognition.

| Stage | Technology |
|---|---|
| Face detection | OpenCV **YuNet** (`cv2.FaceDetectorYN`) |
| Face recognition | OpenCV **SFace** 128-D embeddings (`cv2.FaceRecognizerSF`) |
| Matching | cosine similarity · threshold · margin · one-face-one-student |
| Storage | SQLite (`attendance_data/attendance.db`) |
| Interfaces | Gradio web app · CLI · Python API · Colab notebook |

## ▶️ Run it on Google Colab (nothing to install on your PC)
1. Open <https://colab.research.google.com> → **File ▸ Upload notebook** → pick `Smart_Attendance_Colab.ipynb`.
2. **Runtime ▸ Run all.**
   The notebook writes the project files, downloads the models, runs all tests, runs the demo
   (group photo + video + reports) and launches the web app with a public link.
3. Optional cells: enroll yourself with the webcam and mark attendance in single or group mode.
   Enroll your real students in the web app (tab 1, 3–5 photos each).

> After editing any `.py` file here, rebuild the notebook: `python tools/build_notebook.py`
> (standard library only).

## Two attendance modes
| Mode | Use it for | API | What counts |
|---|---|---|---|
| 👥 **Group** | one class photo / classroom camera / video | `mark_from_image`, `mark_from_video` | every recognised face |
| 🙋 **Single** | kiosk, door camera, phone selfie — one student at a time | `check_in` | only the **closest (largest) face**; background people are ignored |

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
smart_attendance/   the package (config, model_zoo, imaging, face_engine, matcher,
                    database, attendance, visualize, reports, demo_data, colab_utils, cli)
app.py              Gradio web app
tests/              test_core.py (logic, numpy only) · test_pipeline.py (real faces, LFW)
tools/build_notebook.py
Smart_Attendance_Colab.ipynb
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
python -m smart_attendance mark-video --session 1 --video lecture.mp4 --out marked.mp4
python -m smart_attendance report --session 1 --csv session1.csv
python -m smart_attendance report --course CS101
python app.py --share                                              # web app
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
