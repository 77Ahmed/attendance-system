"""Image loading / conversion helpers. Everything internal is BGR uint8 (OpenCV order)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Union

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ImageLike = Union[str, Path, bytes, bytearray, np.ndarray]


def ensure_bgr(img: np.ndarray) -> np.ndarray:
    """Coerce any array image (gray, BGRA, float) into contiguous 3-channel uint8."""
    if img is None:
        raise ValueError("image is None")
    img = np.asarray(img)
    if img.dtype != np.uint8:
        scale = 255.0 if img.size and float(img.max()) <= 1.0 else 1.0
        img = np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(img)


def load_image(src, rgb: bool = False) -> np.ndarray:
    """Load a path / bytes / PIL image / array as BGR uint8.

    Pass ``rgb=True`` when ``src`` is an array in RGB order (Gradio, PIL->numpy, matplotlib).
    """
    if isinstance(src, (str, Path)):
        data = np.fromfile(str(src), dtype=np.uint8)  # works with non-ASCII paths
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {src}")
        return img
    if isinstance(src, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image bytes")
        return img
    if hasattr(src, "convert"):  # PIL.Image
        return cv2.cvtColor(np.asarray(src.convert("RGB")), cv2.COLOR_RGB2BGR)
    arr = np.asarray(src)
    if rgb and arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
    arr = ensure_bgr(arr)
    if rgb and np.asarray(src).ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return arr


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def list_images(folder: Union[str, Path]) -> List[Path]:
    """Image files in a folder (hidden files are skipped)."""
    folder = Path(folder)
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("."))


def crop_box(img: np.ndarray, box: Sequence[int], margin: float = 0.25) -> np.ndarray:
    """Crop (x, y, w, h) with a relative margin, clipped to the image."""
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    H, W = img.shape[:2]
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(W, x + w + mx), min(H, y + h + my)
    if x1 <= x0 or y1 <= y0:
        return img.copy()
    return img[y0:y1, x0:x1].copy()


def save_image(path: Union[str, Path], img: np.ndarray, quality: int = 92) -> Path:
    """Save as JPEG/PNG (by extension); works with non-ASCII paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise ValueError(f"Could not encode image for {path}")
    buf.tofile(str(path))
    return path
