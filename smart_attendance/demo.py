"""Demo with sample faces from the LFW dataset.

Everything goes into its own folder (demo_attendance_data by default). That folder is
deleted and rebuilt on every run, and your real data folder is never touched.

    python -m smart_attendance demo
    python app.py --data-dir demo_attendance_data      # look at the demo in the web app
"""
from __future__ import annotations

import shutil
from datetime import timedelta
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np

from . import demo_data, reports
from .attendance import AttendanceSystem
from .config import Config
from .imaging import save_image

DEMO_DIR = "demo_attendance_data"
COURSE = "Demo class"


def run_demo(data_dir: Union[str, Path] = DEMO_DIR, timezone: Optional[str] = None,
             models_dir: Optional[Union[str, Path]] = None) -> dict:
    data_dir = Path(data_dir)
    if "demo" not in data_dir.resolve().name.lower():
        raise ValueError(f"the demo folder name must contain 'demo' (got {data_dir}), "
                         "so real data is never deleted by mistake")
    shutil.rmtree(data_dir, ignore_errors=True)
    system = AttendanceSystem(Config(data_dir=data_dir, timezone=timezone, models_dir=models_dir))
    out = data_dir / "output"

    people = demo_data.people_with_min_images(demo_data.get_lfw_root(), 10)
    names = sorted(people)[:12]
    strangers = sorted(people)[60:62]
    print("Enrolling 12 sample people, 4 photos each")
    for i, name in enumerate(names):
        print(system.enroll(f"S{i + 1:03d}", name.replace("_", " "), people[name][:4]).summary())

    # group photo: 7 enrolled students and 2 people who are not enrolled
    photo = demo_data.make_group_photo(
        [people[n][5] for n in names[:7]] + [people[n][0] for n in strangers], cols=3)
    group = system.start_session(COURSE)
    res = system.mark_from_image(group, photo)
    print("\nGroup photo:", res.summary())

    # single check-in: one student at a time, only the closest face counts
    single = system.start_session("Demo check-in")
    queue = [("student with a classmate behind",
              demo_data.make_kiosk_photo(people[names[0]][8], background=[people[names[1]][8]])),
             ("next student", demo_data.make_kiosk_photo(people[names[2]][8])),
             ("not enrolled", demo_data.make_kiosk_photo(people[strangers[1]][2])),
             ("first student again", demo_data.make_kiosk_photo(people[names[0]][9]))]
    print("\nSingle check-in:")
    shots = []
    for label, frame in queue:
        r = system.check_in(single, frame)
        print(f"  {label}: {r.message}")
        shots.append(r.annotated)

    # class video; recording starts 9:57 after class start, so later arrivals are late
    scenes = [[people[n][6] for n in names[2:5]],
              [people[n][6] for n in names[7:10]] + [people[strangers[0]][1]],
              [people[n][7] for n in names[8:11]]]
    video = demo_data.make_demo_video(scenes, out / "class_video.avi", seconds_per_scene=2, fps=10)
    start = system.now() - timedelta(minutes=20)
    lecture = system.start_session(COURSE, start_time=start, late_after_minutes=10)
    vres = system.mark_from_video(lecture, video, video_start=start + timedelta(minutes=9, seconds=57),
                                  frame_step=2, min_hits=3, output_path=out / "class_video_marked.avi")
    print("\nClass video:", vres.summary())
    cap = cv2.VideoCapture(str(vres.output_path))
    frames = []
    for i in range(vres.frames_analyzed):
        ok, f = cap.read()
        if ok and i in (5, 15, 25):
            frames.append(f)
    cap.release()

    images = {"group_photo": res.annotated,
              "check_in": np.vstack([np.hstack(shots[:2]), np.hstack(shots[2:])]),
              "class_video": np.vstack(frames) if frames else None}
    for name, img in images.items():
        if img is not None:
            save_image(out / f"{name}.jpg", img)
    csv = reports.export_course_csv(system, COURSE)
    print(f"\nPictures and videos: {out}\nCourse report: {csv}")
    return {"system": system, "course": COURSE, "images": images, "csv": csv,
            "sessions": {"group": group, "check_in": single, "video": lecture}}
