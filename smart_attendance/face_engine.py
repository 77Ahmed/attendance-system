"""Face detection (YuNet) + face embedding (SFace) using OpenCV's DNN face API."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from .imaging import ensure_bgr
from .model_zoo import ensure_model


@dataclass
class DetectedFace:
    """One detected face. ``raw`` is YuNet's 15-value row in original-image coordinates:
    x, y, w, h, 5 landmarks (x, y) and the detection score."""

    raw: np.ndarray
    embedding: Optional[np.ndarray] = None

    @property
    def box(self) -> Tuple[int, int, int, int]:
        x, y, w, h = self.raw[:4]
        return int(round(x)), int(round(y)), int(round(w)), int(round(h))

    @property
    def score(self) -> float:
        return float(self.raw[14])

    @property
    def landmarks(self) -> np.ndarray:
        return self.raw[4:14].reshape(5, 2)

    @property
    def size(self) -> int:
        return int(min(self.raw[2], self.raw[3]))

    @property
    def area(self) -> float:
        return float(self.raw[2] * self.raw[3])


class FaceEngine:
    """Wraps cv2.FaceDetectorYN and cv2.FaceRecognizerSF (OpenCV >= 4.8)."""

    def __init__(self, config: Optional[Config] = None):
        self.cfg = config or Config()
        if not (hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")):
            raise RuntimeError(
                f"OpenCV {cv2.__version__} lacks FaceDetectorYN/FaceRecognizerSF; "
                "install opencv-python>=4.8")
        yunet = ensure_model("yunet", self.cfg.models_dir)
        sface = ensure_model("sface", self.cfg.models_dir)
        self.detector = cv2.FaceDetectorYN.create(
            str(yunet), "", (320, 320),
            self.cfg.detection_score, self.cfg.nms_threshold, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface), "")

    def detect(self, image: np.ndarray) -> List[DetectedFace]:
        image = ensure_bgr(image)
        h, w = image.shape[:2]
        scale, work = 1.0, image
        if max(h, w) > self.cfg.max_image_side:
            scale = self.cfg.max_image_side / float(max(h, w))
            work = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                              interpolation=cv2.INTER_AREA)
        self.detector.setInputSize((work.shape[1], work.shape[0]))
        _, faces = self.detector.detect(work)
        if faces is None or len(faces) == 0:
            return []
        faces = np.asarray(faces, dtype=np.float32).copy()
        if scale != 1.0:
            faces[:, :14] /= scale  # back to original-image coordinates
        return [DetectedFace(raw=row) for row in faces]

    def embed(self, image: np.ndarray, face: DetectedFace) -> np.ndarray:
        """Align the face with its landmarks and return an L2-normalised 128-D embedding."""
        image = ensure_bgr(image)
        aligned = self.recognizer.alignCrop(image, face.raw)
        feat = np.asarray(self.recognizer.feature(aligned), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(feat))
        return feat / norm if norm > 0 else feat

    def analyze(self, image: np.ndarray) -> List[DetectedFace]:
        """Detect all faces and embed those big enough to recognise."""
        image = ensure_bgr(image)
        faces = self.detect(image)
        for face in faces:
            if face.size >= self.cfg.min_face_size:
                face.embedding = self.embed(image, face)
        return faces
