"""Smart Attendance System - face-recognition attendance with OpenCV (YuNet + SFace).

Quick start:
    from smart_attendance import AttendanceSystem, Config
    system = AttendanceSystem(Config(data_dir="attendance_data"))
    system.enroll("S001", "Ali Khan", ["ali1.jpg", "ali2.jpg", "ali3.jpg"])
    session = system.start_session("CS101")
    result = system.mark_from_image(session, "class_photo.jpg")   # group mode
    print(result.summary())
    print(system.check_in(session, "student_at_door.jpg").message)  # single mode
"""
from .attendance import (AttendanceSystem, CheckInResult, EnrollReport, MarkResult,
                         Recognition, VideoResult, parse_person_folder)
from .config import Config

__version__ = "1.2.0"
__all__ = ["AttendanceSystem", "CheckInResult", "Config", "EnrollReport", "MarkResult",
           "Recognition", "VideoResult", "parse_person_folder", "__version__"]
