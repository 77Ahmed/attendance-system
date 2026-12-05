# Smart Attendance System

Takes class attendance with face recognition, from a photo, a video or a webcam.

- Face detection: OpenCV YuNet (`cv2.FaceDetectorYN`)
- Face recognition: OpenCV SFace (`cv2.FaceRecognizerSF`), cosine similarity on 128-number face embeddings
- Storage: SQLite (`attendance_data/attendance.db`)
- Interface: Gradio web app, live camera window, command line, Python

## How to run

There are two ways: in Google Colab, or on your own computer.

### 1. Google Colab (nothing to install)

1. Download `Smart_Attendance_Colab.ipynb` from this repo. It contains the whole project.
2. Go to https://colab.research.google.com, then File > Upload notebook and pick it.
3. Runtime > Run all.

Step 5 opens the web app with a public link. Add your students there and take attendance.
In step 5 you can also set your timezone (Colab runs on UTC) and tick `USE_GOOGLE_DRIVE`
so your data is kept after Colab shuts down.

### 2. On your own computer (VS Code or any terminal)

You need Python 3.10 or newer, and a webcam for the live camera.

```bash
git clone https://github.com/77Ahmed/attendance-system.git
cd attendance-system
python -m venv .venv
.venv\Scripts\activate            # on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m smart_attendance setup  # downloads the two face models, about 37 MB
```

Then:

| What | Command |
|---|---|
| Web app (enroll, take attendance, reports) | `python app.py`, then open http://127.0.0.1:7860 |
| Live camera, one student at a time | `python -m smart_attendance live --course <course> --mode single` |
| Live camera, whole class | `python -m smart_attendance live --course <course> --mode group` |
| Demo with sample faces | `python -m smart_attendance demo` |
| Tests | `python -m pytest tests -v` |

In VS Code: open the folder, pick the `.venv` Python interpreter, then press F5 and choose
what to run (web app, live camera, demo, tests). The notebook also runs in VS Code.

In the live camera window a student is marked after being recognised in 3 frames in a row.
Press Q or Esc to stop.

## Your data and the demo

The web app, the live camera and the command line use `attendance_data`. It only has the
students you add and nothing in it is deleted for you.

The demo uses 12 people from the public LFW photo dataset. It only runs when you ask for it
(`python -m smart_attendance demo`, or tick `RUN_DEMO` in the notebook) and it is saved in a
separate folder, `demo_attendance_data`, which is rebuilt on every demo run. To look at the
demo in the web app: `python app.py --data-dir demo_attendance_data`.

Both folders are in `.gitignore`, so student photos are never uploaded to GitHub.

## Attendance modes

- Group: everyone recognised in a class photo or video is marked
  (`mark_from_image`, `mark_from_video`, `live --mode group`).
- Single: one student at a time, for a door camera or kiosk. Only the closest face counts and
  people in the background are ignored (`check_in`, `live --mode single`). The result is one of
  `marked`, `already_marked`, `unknown`, `no_face` or `too_small`.

## What it does

- Marks every student in a class photo at once.
- Labels people who are not enrolled as Unknown and saves their face for review.
- Never gives the same student to two faces in one photo.
- Marks each student once per session; later sightings are only counted.
- Marks students late when they arrive after the grace period (10 minutes by default).
- In videos, a student has to be seen in several frames before being marked.
- Checks enrollment photos: no face, face too small, several faces, or a face that already
  belongs to another student.
- Saves the face crop that marked each student.
- Reports per session (present, late, absent) and per course (attendance %), with CSV export.

## Project files

```
smart_attendance/   the code (detection, recognition, database, attendance, reports, CLI)
app.py              web app
tests/              test_core.py (logic) and test_pipeline.py (real faces from LFW)
tools/build_notebook.py   builds the notebook from the code files
Smart_Attendance_Colab.ipynb
PLAN.md             design and test plan
```

After changing any `.py` file, rebuild the notebook with `python tools/build_notebook.py`.

## Using it from Python

```python
from smart_attendance import AttendanceSystem, Config, reports

system = AttendanceSystem(Config(data_dir="attendance_data"))
system.enroll("S001", "Ali Khan", ["ali1.jpg", "ali2.jpg", "ali3.jpg"])
system.enroll_folder("my_class/")        # my_class/S002_Sara_Ahmed/*.jpg ...

session = system.start_session("CS101", late_after_minutes=10)
print(system.mark_from_image(session, "class_photo.jpg").summary())   # group
print(system.check_in(session, "student_at_door.jpg").message)        # single
system.mark_from_video(session, "lecture.mp4", output_path="lecture_marked.mp4")

print(reports.session_table(system, session))
reports.export_session_csv(system, session)
```

To change a student's photos without losing their attendance:
`system.enroll("S001", "Ali Khan", ["new.jpg"], replace=True)`.

## Command line

```bash
python -m smart_attendance setup
python -m smart_attendance enroll --folder my_class/
python -m smart_attendance start-session --course CS101 --late-after 10
python -m smart_attendance mark --session 1 --image class.jpg --out marked.jpg
python -m smart_attendance check-in --session 1 --image ali.jpg sara.jpg --out-dir out/
python -m smart_attendance live --course CS101 --mode single
python -m smart_attendance mark-video --session 1 --video lecture.mp4 --out marked.mp4
python -m smart_attendance report --session 1 --csv session1.csv
python -m smart_attendance report --course CS101
python -m smart_attendance --timezone Asia/Karachi report --course CS101
```

## Settings (`Config`)

| Setting | Default | What it does |
|---|---|---|
| `match_threshold` | 0.40 | higher means fewer wrong matches but more Unknown |
| `min_margin` | 0.0 | required gap between the best and second best student |
| `detection_score` | 0.85 | how sure the detector must be that it is a face |
| `min_face_size` | 32 px | smaller faces are not recognised |
| `late_after_minutes` | 10 | grace period before a student is late |
| `timezone` | computer clock | for example `Asia/Karachi`; set it on Colab, which uses UTC |
| `video_frame_step`, `video_min_hits` | 5, 3 | which video frames are checked, and how many sightings are needed |

## Tips

Enroll 3 to 5 photos per student: front, slightly left, slightly right, in good light.
In class photos faces should be at least about 60 pixels wide.

## Limitations

There is no liveness check yet, so a printed photo of a student could be recognised.
