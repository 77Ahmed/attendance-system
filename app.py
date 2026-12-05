"""Smart Attendance System - Gradio web app.

Run locally/Colab:   python app.py --share
From a notebook:     from app import build_app; build_app(system).launch(share=True)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import pandas as pd

from smart_attendance import AttendanceSystem, Config, reports
from smart_attendance.imaging import bgr_to_rgb, load_image

STUDENT_COLUMNS = ["student_id", "name", "n_photos", "created_at"]


def build_app(system: AttendanceSystem) -> gr.Blocks:
    # ------------------------------------------------------------------ helpers
    def students_df():
        return pd.DataFrame(system.students(), columns=STUDENT_COLUMNS)

    def session_choices():
        return [f"{s['session_id']} | {s['course']} | {s['start_time']}" for s in system.db.list_sessions()]

    def session_id_of(choice):
        if not choice:
            raise gr.Error("Start or select a session first.")
        return int(str(choice).split("|")[0])

    def sessions_dropdown(value=None):
        choices = session_choices()
        return gr.Dropdown(choices=choices, value=value or (choices[0] if choices else None))

    def courses_dropdown():
        courses = system.db.list_courses()
        return gr.Dropdown(choices=courses, value=courses[0] if courses else None)

    # ----------------------------------------------------------------- handlers
    def do_enroll(student_id, name, files, webcam):
        images = [getattr(f, "name", f) for f in (files or [])]
        if webcam is not None:
            images.append(load_image(webcam, rgb=True))
        if not (student_id or "").strip() or not (name or "").strip():
            raise gr.Error("Student ID and name are required.")
        if not images:
            raise gr.Error("Add at least one face photo (3-5 recommended).")
        rep = system.enroll(student_id, name, images)
        msg = ("✅ " if rep.ok else "❌ ") + rep.summary().replace("\n", "  \n")
        if rep.ok:   # clear the form so the next student never inherits these photos
            return msg, students_df(), "", "", None, None
        return msg, students_df(), student_id, name, files, webcam

    def do_delete(student_id):
        if not (student_id or "").strip():
            raise gr.Error("Enter the Student ID to delete.")
        ok = system.delete_student(student_id.strip())
        msg = (f"🗑️ Deleted {student_id} (face photos and attendance records)" if ok
               else f"No student {student_id}")
        return msg, students_df()

    def do_start(course, late_after):
        course = (course or "").strip()
        if not course:
            raise gr.Error("Type the course name first.")
        sid = system.start_session(course, late_after_minutes=int(late_after or 0))
        choice = next(c for c in session_choices() if c.startswith(f"{sid} |"))
        return sessions_dropdown(choice), f"▶️ Started session {sid} ({course})"

    def do_mark(choice, image):
        sid = session_id_of(choice)
        if image is None:
            raise gr.Error("Upload a photo or take one with the webcam.")
        res = system.mark_from_image(sid, load_image(image, rgb=True))
        return bgr_to_rgb(res.annotated), res.summary(), reports.session_table(system, sid)

    icons = {"marked": "✅", "already_marked": "ℹ️", "unknown": "❌", "no_face": "⚠️", "too_small": "⚠️"}

    def do_check_in(choice, image):
        sid = session_id_of(choice)
        if image is None:
            raise gr.Error("Take a photo with the webcam or upload one.")
        res = system.check_in(sid, load_image(image, rgb=True))
        return (bgr_to_rgb(res.annotated), f"## {icons[res.outcome]} {res.message}",
                reports.session_table(system, sid))

    def do_video(choice, video, step, min_hits):
        sid = session_id_of(choice)
        if not video:
            raise gr.Error("Upload a video first.")
        out = system.cfg.reports_dir / f"session_{sid}_annotated.mp4"
        res = system.mark_from_video(sid, video, frame_step=int(step), min_hits=int(min_hits),
                                     output_path=out)
        return res.summary(), reports.session_table(system, sid), str(out)

    def do_report(choice):
        sid = session_id_of(choice)
        s = reports.session_summary(system, sid)
        text = (f"**Session {sid}** — enrolled {s['enrolled']} · present {s['present']} · "
                f"late {s['late']} · absent {s['absent']} · attendance {s['attendance_pct']}%")
        return text, reports.session_table(system, sid), str(reports.export_session_csv(system, sid))

    def do_course(course):
        if not course:
            raise gr.Error("Select a course.")
        return reports.course_summary(system, course), str(reports.export_course_csv(system, course))

    def do_unknown(choice):
        sid = session_id_of(choice)
        return [r["image_path"] for r in system.db.list_unknown(sid)
                if r["image_path"] and Path(r["image_path"]).exists()]

    # --------------------------------------------------------------------- layout
    with gr.Blocks(title="Smart Attendance System") as ui:
        gr.Markdown("# 🎓 Smart Attendance System\n"
                    "Face-recognition attendance · OpenCV YuNet detector + SFace recogniser")

        with gr.Tab("1 · Enroll students"):
            with gr.Row():
                with gr.Column():
                    e_id = gr.Textbox(label="Student ID", placeholder="S001")
                    e_name = gr.Textbox(label="Full name", placeholder="Ali Khan")
                    e_files = gr.File(label="Face photos (3–5 recommended)", file_count="multiple",
                                      file_types=["image"], type="filepath")
                    e_cam = gr.Image(label="…or take a photo", sources=["webcam"], type="numpy")
                    with gr.Row():
                        e_btn = gr.Button("Enroll", variant="primary")
                        d_btn = gr.Button("Delete student", variant="stop")
                with gr.Column():
                    e_msg = gr.Markdown()
                    e_table = gr.Dataframe(value=students_df(), label="Enrolled students",
                                           interactive=False)
            e_btn.click(do_enroll, [e_id, e_name, e_files, e_cam],
                        [e_msg, e_table, e_id, e_name, e_files, e_cam])
            d_btn.click(do_delete, [e_id], [e_msg, e_table])

        with gr.Tab("2 · Take attendance"):
            with gr.Row():
                s_course = gr.Textbox(label="Course", placeholder="e.g. CS101")
                s_late = gr.Number(label="Late after (minutes)", value=system.cfg.late_after_minutes,
                                   precision=0)
                s_btn = gr.Button("Start new session", variant="primary")
            s_choice = gr.Dropdown(label="Session", choices=session_choices(), interactive=True)
            s_msg = gr.Markdown()
            s_btn.click(do_start, [s_course, s_late], [s_choice, s_msg])
            with gr.Tab("🙋 Single check-in"):
                gr.Markdown("One student at a time (kiosk / door camera). Only the **closest face** "
                            "counts; people in the background are ignored.")
                with gr.Row():
                    k_img = gr.Image(label="Student", sources=["webcam", "upload"], type="numpy")
                    k_out = gr.Image(label="Result", type="numpy")
                k_btn = gr.Button("Check in", variant="primary")
                k_msg = gr.Markdown()
                k_table = gr.Dataframe(label="Session roster", interactive=False)
                k_btn.click(do_check_in, [s_choice, k_img], [k_out, k_msg, k_table])
            with gr.Tab("👥 Group photo"):
                gr.Markdown("Everyone in the photo is recognised and marked at once.")
                with gr.Row():
                    m_img = gr.Image(label="Class photo", sources=["upload", "webcam"], type="numpy")
                    m_out = gr.Image(label="Result", type="numpy")
                m_btn = gr.Button("Mark attendance", variant="primary")
                m_msg = gr.Markdown()
                m_table = gr.Dataframe(label="Session roster", interactive=False)
                m_btn.click(do_mark, [s_choice, m_img], [m_out, m_msg, m_table])
            with gr.Tab("🎬 Video"):
                v_in = gr.Video(label="Class video")
                with gr.Row():
                    v_step = gr.Slider(1, 30, value=system.cfg.video_frame_step, step=1,
                                       label="Analyse every Nth frame")
                    v_hits = gr.Slider(1, 10, value=system.cfg.video_min_hits, step=1,
                                       label="Sightings needed to mark")
                v_btn = gr.Button("Process video", variant="primary")
                v_msg = gr.Markdown()
                v_table = gr.Dataframe(label="Session roster", interactive=False)
                v_file = gr.File(label="Annotated video")
                v_btn.click(do_video, [s_choice, v_in, v_step, v_hits], [v_msg, v_table, v_file])

        with gr.Tab("3 · Reports"):
            with gr.Row():
                r_choice = gr.Dropdown(label="Session", choices=session_choices(), interactive=True)
                r_btn = gr.Button("Session report", variant="primary")
            r_msg = gr.Markdown()
            r_table = gr.Dataframe(interactive=False)
            r_csv = gr.File(label="CSV")
            r_btn.click(do_report, [r_choice], [r_msg, r_table, r_csv])
            u_btn = gr.Button("Show unknown faces in this session")
            u_gallery = gr.Gallery(label="Unknown faces", columns=6, height="auto")
            u_btn.click(do_unknown, [r_choice], [u_gallery])
            gr.Markdown("### Course summary")
            with gr.Row():
                c_choice = gr.Dropdown(label="Course", choices=system.db.list_courses(), interactive=True)
                c_btn = gr.Button("Course report")
            c_table = gr.Dataframe(interactive=False)
            c_csv = gr.File(label="CSV")
            c_btn.click(do_course, [c_choice], [c_table, c_csv])

        # keep dropdowns / tables fresh on page load and after a session starts
        ui.load(lambda: (students_df(), sessions_dropdown(), sessions_dropdown(), courses_dropdown()),
                  None, [e_table, s_choice, r_choice, c_choice])
        s_choice.change(lambda c: (gr.Dropdown(choices=session_choices(), value=c), courses_dropdown()),
                        [s_choice], [r_choice, c_choice])
    return ui


def main() -> None:
    p = argparse.ArgumentParser(description="Smart Attendance web app")
    p.add_argument("--data-dir", default="attendance_data")
    p.add_argument("--share", action="store_true", help="create a public gradio.live link")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--timezone", help="e.g. Asia/Karachi (default: machine clock, UTC on Colab)")
    args = p.parse_args()
    system = AttendanceSystem(Config(data_dir=args.data_dir, timezone=args.timezone))
    build_app(system).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
