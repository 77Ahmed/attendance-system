# Smart Attendance System: plan

## Goal
Mark attendance automatically from a photo, a video or a webcam by recognising the faces of
enrolled students. Keep everything in a database and make reports.
The code is written in this folder. It is tested on Google Colab, and it can also run on
your own computer.

## Tools
| Part | Choice | Reason |
|---|---|---|
| Face detection | OpenCV YuNet (`face_detection_yunet_2023mar.onnx`, about 230 KB) | fast, finds many faces in one image, built into OpenCV 4.8+ |
| Face recognition | OpenCV SFace (`face_recognition_sface_2021dec.onnx`, about 37 MB) | 128-number embeddings, 99.4% on LFW, no dlib needed |
| Matching | cosine similarity with a threshold, optional margin, one face per student per photo | people who are not enrolled become Unknown |
| Storage | SQLite | no setup, one file |
| Reports | pandas and CSV | already on Colab |
| Interface | Gradio web app, live camera window, command line | easy for a teacher to use |
| Test data | LFW (Labeled Faces in the Wild) | real faces of real people, so the accuracy numbers mean something |

## Code layout
```
smart_attendance/
  config.py       thresholds and folders
  model_zoo.py    downloads and checks the two models
  imaging.py      load, crop and save images
  face_engine.py  YuNet detection and SFace embeddings
  matcher.py      matches faces to students
  database.py     SQLite: students, embeddings, sessions, attendance, unknown faces
  attendance.py   enroll, sessions, attendance from image / video, rosters
  live.py         live camera window
  visualize.py    draws boxes and names
  reports.py      tables and CSV export
  demo_data.py    LFW download, sample group photos and videos
  demo.py         the demo (own folder, demo_attendance_data)
  colab_utils.py  webcam photo in Colab or locally, show images
  cli.py          command line
app.py            web app
tests/            test_core.py (logic only) and test_pipeline.py (real faces)
tools/build_notebook.py   puts all code into the notebook
```

## Attendance modes
- Group (`mark_from_image`, `mark_from_video`): every face in a class photo or video is marked.
- Single (`check_in`): one student at a time at a door camera. Only the closest face is used and
  people behind are ignored. The result is `marked`, `already_marked`, `unknown`, `no_face` or
  `too_small`.

## Features
1. Many faces in one photo.
2. People who are not enrolled are marked Unknown, cropped and logged.
3. Two faces in one photo can not both be the same student.
4. A student is marked once per session.
5. Present or late, from the session start plus a grace period.
6. In videos a student must be seen in several frames before being marked.
7. Enrollment checks: no face, small face, several faces, or a face that belongs to another student.
8. The face crop that marked each student is saved.
9. Reports per session and per course, with CSV export.

## Real data and demo data
- Real use (web app, live camera, command line) uses `attendance_data`. It only holds the
  students the user adds and is never reset.
- The demo uses LFW sample faces, only runs when asked, and is kept in `demo_attendance_data`.

## Tests
| Test | Pass when |
|---|---|
| matching, unique assignment, margin | exact |
| database save, load and delete | exact |
| once per session, late status, rosters, course stats | exact |
| single check-in rules, live camera logic | exact |
| a new database starts empty | exact |
| detection on portraits | at least 90% of images have a face |
| same person scores higher than different people | always |
| 20 enrolled people, unseen photos | at least 85% correct |
| 15 people not enrolled | at most 15% wrongly accepted |
| group photo, 6 students and 3 strangers | at least 5 of 6 found, at most 1 wrong |
| single check-in with a classmate behind | right student marked, classmate ignored |
| class video | all 3 students marked, stranger not marked |
| reports and CSV | absent count right, CSV written |

## Versions
- 1.0: package, command line, web app, tests, Colab notebook.
- 1.1: single check-in mode. Full notebook run on Colab passed.
- 1.2: fixes: re-enrolling keeps attendance history, timezone setting, cleaner errors.
- 1.3: runs in Colab or on your own computer; live camera window.
- 1.4: real data and demo data kept apart; the notebook uses the web app for enrolling and
  attendance; demo command for local use; plain text everywhere.

## Later
Liveness check (blink or depth), course rosters, GPU support, face tracking for crowded
videos, cloud sync, e-mail alerts for absent students.
