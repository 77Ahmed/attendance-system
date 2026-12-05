# Smart Attendance System (Computer Vision) — Plan

## Goal
Mark attendance automatically from a **photo, video or webcam** by recognising
enrolled students' faces. Store everything in a database and produce reports.
Development happens in this folder; **all running/testing happens on Google Colab**
(nothing is installed on the local PC).

## Technology choices
| Part | Choice | Why |
|---|---|---|
| Face detection | OpenCV **YuNet** (`face_detection_yunet_2023mar.onnx`, ~230 KB) | Fast, accurate, handles many faces per image, ships with OpenCV ≥ 4.8 API |
| Face recognition | OpenCV **SFace** (`face_recognition_sface_2021dec.onnx`, ~37 MB) | 128-D embeddings, 99.4 % on LFW, no dlib compile needed |
| Matching | Cosine similarity, threshold + optional margin, one-to-one assignment per frame | Open-set: strangers become *Unknown* |
| Storage | SQLite (stdlib) | Zero setup, single file, portable |
| Reports | pandas + CSV | Already on Colab |
| UI | Gradio web app (`share=True` link from Colab) + CLI | Usable by a teacher, demo-able |
| Test data | LFW (Labeled Faces in the Wild) via scikit-learn / direct download | Real faces, real identities → real accuracy numbers |

## Architecture
```
smart_attendance/
  config.py       all thresholds & paths (one dataclass)
  model_zoo.py    download + verify ONNX models (3 mirror URLs)
  imaging.py      load/convert/crop/save images (unicode-safe)
  face_engine.py  YuNet detect → SFace align+embed
  matcher.py      FaceGallery: vectorised cosine matching, margin, unique assignment
  database.py     SQLite: students, embeddings, sessions, attendance, unknown_faces
  attendance.py   AttendanceSystem: enroll, sessions, mark from image/video, rosters
  visualize.py    draw boxes/labels (green present, orange late, red unknown)
  reports.py      DataFrames + CSV export (session table, course summary)
  demo_data.py    LFW download, group-photo & demo-video generators
  colab_utils.py  Colab webcam capture (JS) + image display
  cli.py          command-line interface
app.py            Gradio web app (Enroll / Take attendance / Reports)
tests/
  test_core.py      logic tests — numpy only (run locally AND on Colab)
  test_pipeline.py  end-to-end CV tests on LFW (Colab)
tools/build_notebook.py  packs all source files into the Colab notebook
Smart_Attendance_Colab.ipynb  one-file Colab runner (writes code, tests, demo, app)
```

## Attendance modes
* **Group** (`mark_from_image`, `mark_from_video`) — every face in a class photo / video is marked.
* **Single** (`check_in`) — kiosk / door camera, one student at a time: only the largest (closest)
  face is recognised, background people are ignored; returns one outcome
  (`marked`, `already_marked`, `unknown`, `no_face`, `too_small`) with a ready-to-show message.

## "Smart" features
1. **Multi-face recognition** — a whole class photo is processed in one shot.
2. **Open-set rejection** — unknown people are labelled *Unknown*, cropped and logged for review.
3. **One-to-one assignment** — two faces in the same frame can never both claim the same student.
4. **Duplicate-proof marking** — a student is marked once per session; later sightings only raise the count/confidence.
5. **Late detection** — status `present` / `late` from session start + grace minutes.
6. **Video temporal voting** — a student must be seen in *N* sampled frames before being marked (kills one-frame false positives).
7. **Enrollment quality checks** — rejects photos with no face / tiny face, warns on multiple faces, warns if the
   new face already looks like another enrolled student (duplicate enrollment / proxy attendance).
8. **Evidence snapshots** — the face crop that triggered each mark is saved.
9. **Reports** — per-session roster (present / late / absent), per-course attendance %, CSV export.

## Test plan (run on Colab)
| Test | What it proves | Pass criterion |
|---|---|---|
| core: gallery match / margin / unique assignment | matching logic | exact |
| core: DB roundtrip, cascade delete | storage | exact |
| core: dedupe + late status + roster + course stats | attendance rules | exact |
| pipeline: detection on portraits | YuNet works | ≥ 90 % images have a face |
| pipeline: embeddings discriminative | SFace works | same-person sim > different-person sim |
| pipeline: closed-set identification (20 people, 4 enroll imgs, unseen probes) | recognition accuracy | ≥ 85 % |
| pipeline: open-set strangers (15 non-enrolled people) | rejects unknowns | false-accept ≤ 15 % |
| pipeline: group photo (6 enrolled + 3 strangers) | multi-face attendance | ≥ 5/6 found, ≤ 1 wrong |
| core: single check-in (closest face, already-marked, late, unknown, no face, too small) | single-mode rules | exact |
| pipeline: single check-in with a classmate in the background | single mode on real faces | right student marked, background ignored, repeat = already marked, stranger = unknown |
| pipeline: duplicate + late | rules on real faces | exact |
| pipeline: synthetic class video | temporal voting | all 3 students marked, no stranger |
| pipeline: reports / CSV | output | absent count correct, CSV written |

## Execution steps
1. Write package modules (config → models → engine → matcher → db → attendance → viz → reports).
2. Write CLI + Gradio app + Colab helpers + demo-data generators.
3. Write tests (core + pipeline).
4. Build `Smart_Attendance_Colab.ipynb` from sources with `tools/build_notebook.py`.
5. Locally: syntax-check everything and run `tests/test_core.py` (numpy only, no installs).
6. On Colab: Run all → unit tests → your (empty) database → enroll with webcam / web app → Gradio app;
   tick `RUN_DEMO` for the real-face tests and the LFW demo (separate folder).

## Status — v1.4.0
All execution steps are done.
* v1.0 — package, CLI, Gradio app, tests, Colab notebook (group photo + video).
* v1.1 — single-person check-in mode (`check_in`) in API, CLI, app, notebook and tests.
  Full notebook run on Google Colab: all tests and demos passed.
* v1.2 — review fixes: `replace=True` keeps attendance history; `Config.timezone` (Colab is UTC);
  web-app enroll form clears after success; course names normalised in `session_for_day`;
  clean CLI errors; safer dataset download. 16 logic tests pass locally; the end-to-end suite
  runs on Colab.

* v1.3 — two ways to run: (1) notebook on Colab, also runnable in local Jupyter / VS Code;
  (2) local install with web app, VS Code run configurations and a new **live camera window**
  (`python -m smart_attendance live`, single or group mode, confirmed over several frames).

* v1.4 — real use and demo kept apart: the real database (`attendance_data/`) holds only the
  students the user enrolls and is never reset; the LFW demo is opt-in (`RUN_DEMO`) and writes only
  to `demo_attendance_data/`. Notebook reordered (real use first, demo last), optional Google Drive
  storage on Colab, no pre-filled course or student names in the app, CLI or VS Code configs.
  The notebook's separate enroll / webcam-attendance steps were dropped: the web app does both.

## Future extensions (not in v1)
Liveness / anti-spoofing (blink or depth model), per-course rosters, GPU (CUDA) backend,
face tracking (SORT/ByteTrack) for crowded videos, cloud DB sync, e-mail absence alerts.
