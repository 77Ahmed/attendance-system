"""Command-line interface.

Examples
  python -m smart_attendance setup
  python -m smart_attendance enroll --folder dataset/            # dataset/S001_Ali_Khan/*.jpg
  python -m smart_attendance enroll --id S002 --name "Sara" --images a.jpg b.jpg c.jpg
  python -m smart_attendance start-session --course CS101 --late-after 10
  python -m smart_attendance mark --session 1 --image class.jpg --out class_marked.jpg      # group
  python -m smart_attendance check-in --session 1 --image ali.jpg sara.jpg --out-dir out/  # single
  python -m smart_attendance live --course CS101 --mode single   # webcam window (local only)
  python -m smart_attendance mark-video --session 1 --video lecture.mp4 --out lecture_marked.mp4
  python -m smart_attendance report --session 1 --csv report.csv
  python -m smart_attendance report --course CS101
  python -m smart_attendance demo        # sample faces, in its own folder demo_attendance_data
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from .attendance import AttendanceSystem
from .config import Config


def _print_table(rows: List[dict], columns: List[str]) -> None:
    if not rows:
        print("(no rows)")
        return
    cells = [[("" if r.get(c) is None else str(r.get(c))) for c in columns] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(columns)]
    print("  ".join(c.ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="smart_attendance", description="Face-recognition attendance system")
    p.add_argument("--data-dir", default="attendance_data", help="database / snapshots folder")
    p.add_argument("--threshold", type=float, help="cosine match threshold (default 0.40)")
    p.add_argument("--timezone", help="e.g. Asia/Karachi (default: machine clock, UTC on Colab)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("setup", help="download the face models")

    e = sub.add_parser("enroll", help="enroll students")
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--folder", help="folder with one sub-folder per student: <ID>_<Name>/")
    g.add_argument("--images", nargs="+", help="photos of ONE student (use with --id and --name)")
    e.add_argument("--id")
    e.add_argument("--name")

    sub.add_parser("students", help="list enrolled students")

    s = sub.add_parser("start-session", help="start a class session")
    s.add_argument("--course", required=True)
    s.add_argument("--late-after", type=int, help="minutes after start counted as late")
    s.add_argument("--start", help="ISO start time, e.g. 2026-12-05T09:00 (default: now)")

    ss = sub.add_parser("sessions", help="list sessions")
    ss.add_argument("--course")

    m = sub.add_parser("mark", help="GROUP mode: mark everyone in a photo")
    m.add_argument("--session", type=int, required=True)
    m.add_argument("--image", required=True)
    m.add_argument("--out", help="save the annotated image here")

    c = sub.add_parser("check-in", help="SINGLE mode: one student per photo (closest face only)")
    c.add_argument("--session", type=int, required=True)
    c.add_argument("--image", nargs="+", required=True, help="one photo per student, in arrival order")
    c.add_argument("--out-dir", help="save annotated photos in this folder")

    lv = sub.add_parser("live", help="LIVE webcam attendance in a window (local only, Q to quit)")
    g = lv.add_mutually_exclusive_group(required=True)
    g.add_argument("--session", type=int)
    g.add_argument("--course", help="use today's session of this course (created if needed)")
    lv.add_argument("--mode", choices=["single", "group"], default="single")
    lv.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    lv.add_argument("--step", type=int, default=2, help="analyse every Nth frame")
    lv.add_argument("--min-hits", type=int, default=3, help="frames needed to confirm a student")

    v = sub.add_parser("mark-video", help="mark attendance from a video file")
    v.add_argument("--session", type=int, required=True)
    v.add_argument("--video", required=True)
    v.add_argument("--out", help="save the annotated video here (.mp4/.avi)")
    v.add_argument("--video-start", help="ISO time the recording started (default: session start)")
    v.add_argument("--step", type=int, help="analyse every Nth frame")
    v.add_argument("--min-hits", type=int, help="sightings needed to mark a student")

    r = sub.add_parser("report", help="show / export reports")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--session", type=int)
    g.add_argument("--course")
    r.add_argument("--csv", help="also write the report to this CSV file")

    d = sub.add_parser("demo", help="demo with sample faces (own folder, your data is not touched)")
    d.add_argument("--demo-dir", default="demo_attendance_data",
                   help="demo folder, deleted and rebuilt on every run")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:   # bad id / path / download
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    if getattr(args, "course", None) is not None and not args.course.strip():
        raise ValueError("--course is empty: type the course name, e.g. --course CS101")
    cfg = Config(data_dir=args.data_dir, timezone=args.timezone)
    if args.threshold is not None:
        cfg.match_threshold = args.threshold

    if args.cmd == "setup":
        from .model_zoo import ensure_all
        for name, path in ensure_all(cfg.models_dir).items():
            print(f"{name}: {path}")
        return 0

    if args.cmd == "demo":
        from pathlib import Path
        from .demo import run_demo
        if Path(args.demo_dir).resolve() == cfg.data_dir.resolve():
            raise ValueError("--demo-dir must not be your data folder")
        run_demo(args.demo_dir, timezone=args.timezone, models_dir=cfg.models_dir)
        print(f"See it in the web app: python app.py --data-dir {args.demo_dir}")
        return 0

    system = AttendanceSystem(cfg)

    if args.cmd == "enroll":
        if args.folder:
            reports = system.enroll_folder(args.folder)
        else:
            if not (args.id and args.name):
                print("--images needs --id and --name", file=sys.stderr)
                return 2
            reports = [system.enroll(args.id, args.name, args.images)]
        for rep in reports:
            print(rep.summary())
        return 0 if reports and all(r.ok for r in reports) else 1

    if args.cmd == "students":
        _print_table(system.students(), ["student_id", "name", "n_photos", "created_at"])
    elif args.cmd == "start-session":
        sid = system.start_session(args.course, args.start, args.late_after)
        print(f"Started session {sid} for {args.course}")
    elif args.cmd == "sessions":
        _print_table(system.db.list_sessions(args.course),
                     ["session_id", "course", "start_time", "late_after_minutes"])
    elif args.cmd == "mark":
        res = system.mark_from_image(args.session, args.image)
        print(res.summary())
        if args.out:
            from .imaging import save_image
            print(f"Annotated image: {save_image(args.out, res.annotated)}")
    elif args.cmd == "check-in":
        from pathlib import Path
        from .imaging import save_image
        for path in args.image:
            try:
                res = system.check_in(args.session, path)
            except (ValueError, FileNotFoundError) as exc:   # one bad photo must not stop the queue
                print(f"{Path(path).name}: error: {exc}")
                continue
            print(f"{Path(path).name}: {res.message}")
            if args.out_dir:
                save_image(Path(args.out_dir) / f"checkin_{Path(path).stem}.jpg", res.annotated)
    elif args.cmd == "live":
        from .live import run_live
        sid = args.session if args.session is not None else system.session_for_day(args.course)
        print(f"Live {args.mode} mode, session {sid}. Press Q or ESC in the window to stop.")
        print(run_live(system, sid, camera=args.camera, mode=args.mode,
                       frame_step=args.step, min_hits=args.min_hits))
    elif args.cmd == "mark-video":
        res = system.mark_from_video(args.session, args.video, video_start=args.video_start,
                                     frame_step=args.step, min_hits=args.min_hits,
                                     output_path=args.out)
        print(res.summary())
    elif args.cmd == "report":
        from . import reports
        if args.session is not None:
            rows = system.session_roster(args.session)
            _print_table(rows, reports.ROSTER_COLUMNS[:-1])
            print(reports.session_summary(system, args.session))
            if args.csv:
                print(f"CSV: {reports.export_session_csv(system, args.session, args.csv)}")
        else:
            _print_table(system.course_stats(args.course), reports.COURSE_COLUMNS)
            if args.csv:
                print(f"CSV: {reports.export_course_csv(system, args.course, args.csv)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
