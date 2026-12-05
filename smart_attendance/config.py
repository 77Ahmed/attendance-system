"""Central configuration for the Smart Attendance System."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class Config:
    # Storage: database, evidence snapshots, unknown faces and reports live here.
    data_dir: Path = Path("attendance_data")
    # Model weights cache. Defaults to $SMART_ATTENDANCE_MODELS or <data_dir>/models.
    models_dir: Optional[Path] = None

    # Face detection (YuNet)
    detection_score: float = 0.85     # minimum detector confidence
    nms_threshold: float = 0.3
    max_image_side: int = 1280        # big photos are downscaled before detection
    min_face_size: int = 32           # faces smaller than this (px) are not recognised

    # Face recognition (SFace, cosine similarity of L2-normalised 128-D embeddings)
    match_threshold: float = 0.40     # OpenCV recommends 0.363 for 1:1 verification
    min_margin: float = 0.0           # require best - second_best >= margin (0 = off)

    # Attendance rules
    timezone: Optional[str] = None    # e.g. "Asia/Karachi"; None = machine clock (UTC on Colab)
    late_after_minutes: int = 10
    save_snapshots: bool = True       # keep the face crop that triggered each mark
    save_unknown_faces: bool = True
    max_unknown_per_session: int = 50

    # Video processing
    video_frame_step: int = 5         # analyse every Nth frame
    video_min_hits: int = 3           # sightings needed before a student is marked
    video_unknown_interval_s: float = 2.0  # log an unknown face at most this often

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        models = self.models_dir or os.environ.get("SMART_ATTENDANCE_MODELS")
        self.models_dir = Path(models) if models else self.data_dir / "models"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "attendance.db"

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"

    @property
    def unknown_dir(self) -> Path:
        return self.data_dir / "unknown_faces"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.models_dir, self.snapshots_dir,
                  self.unknown_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
