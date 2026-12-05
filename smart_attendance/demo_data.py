"""Demo / test data: the LFW face dataset plus synthetic group photos and class videos."""
from __future__ import annotations

import math
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import cv2
import numpy as np

from .imaging import load_image

# lfw-funneled.tgz (~233 MB) - the same archive scikit-learn's fetch_lfw_people uses.
LFW_URL = "https://ndownloader.figshare.com/files/5976015"


def _default_data_home() -> Path:
    try:
        from sklearn.datasets import get_data_home
        return Path(get_data_home())
    except Exception:
        return Path.home() / "scikit_learn_data"


def _ready(root: Path) -> bool:
    return root.is_dir() and (root / "George_W_Bush").is_dir()


def get_lfw_root(data_home: Optional[Union[str, Path]] = None, verbose: bool = True) -> Path:
    """Return the folder of LFW (funneled) images: <root>/<Person_Name>/<Person_Name>_0001.jpg."""
    data_home = Path(data_home) if data_home else _default_data_home()
    lfw_home = data_home / "lfw_home"
    root = lfw_home / "lfw_funneled"
    if _ready(root):
        return root
    try:  # 1) let scikit-learn download + extract it
        from sklearn.datasets import fetch_lfw_people
        if verbose:
            print("Downloading LFW with scikit-learn (~233 MB, one time)...")
        fetch_lfw_people(data_home=str(data_home), min_faces_per_person=70, resize=0.1,
                         download_if_missing=True)
        if _ready(root):
            return root
    except Exception as exc:
        if verbose:
            print(f"scikit-learn download failed ({exc}); trying direct download")
    # 2) direct download
    lfw_home.mkdir(parents=True, exist_ok=True)
    archive = lfw_home / "lfw-funneled.tgz"
    if not archive.exists() or archive.stat().st_size < 100_000_000:
        part = archive.with_name(archive.name + ".part")   # never leave a half file behind
        req = urllib.request.Request(LFW_URL, headers={"User-Agent": "smart-attendance/1.0"})
        with urllib.request.urlopen(req, timeout=300) as resp, open(part, "wb") as fh:
            shutil.copyfileobj(resp, fh)
        part.replace(archive)
    with tarfile.open(archive) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(lfw_home, filter="data")
        else:
            tar.extractall(lfw_home)
    if not _ready(root):
        raise RuntimeError(f"LFW not found under {root}")
    return root


def people_with_min_images(root: Union[str, Path], min_images: int = 10) -> Dict[str, List[Path]]:
    """{person_name: [image paths]} for people with at least ``min_images`` photos, sorted by name."""
    out = {}
    for person in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        imgs = sorted(person.glob("*.jpg"))
        if len(imgs) >= min_images:
            out[person.name] = imgs
    return out


def face_tile(path: Union[str, Path], size: int = 200, keep: float = 0.72) -> np.ndarray:
    """Centre-crop an LFW image (face is centred) so background people are removed."""
    img = load_image(path)
    h, w = img.shape[:2]
    c = int(min(h, w) * keep)
    y0, x0 = (h - c) // 2, (w - c) // 2
    return cv2.resize(img[y0:y0 + c, x0:x0 + c], (size, size), interpolation=cv2.INTER_CUBIC)


def make_group_photo(paths: Sequence[Union[str, Path]], cols: int = 3, cell: int = 200,
                     pad: int = 30, rows: Optional[int] = None,
                     bg=(235, 235, 235)) -> np.ndarray:
    """Tile face photos into one 'class photo' (BGR)."""
    rows = rows or max(1, math.ceil(len(paths) / cols))
    H = rows * cell + (rows + 1) * pad
    W = cols * cell + (cols + 1) * pad
    canvas = np.full((H, W, 3), bg, np.uint8)
    for i, p in enumerate(paths[: rows * cols]):
        r, c = divmod(i, cols)
        y, x = pad + r * (cell + pad), pad + c * (cell + pad)
        canvas[y:y + cell, x:x + cell] = face_tile(p, cell)
    return canvas


def make_kiosk_photo(main: Union[str, Path], background: Sequence[Union[str, Path]] = (),
                     width: int = 640, height: int = 480, main_size: int = 300,
                     bg_size: int = 120, bg=(225, 225, 225)) -> np.ndarray:
    """A 'single check-in' camera frame: one student close to the camera (big face in the
    centre) and optionally up to 4 people further back (small faces in the corners)."""
    canvas = np.full((height, width, 3), bg, np.uint8)
    m = 15
    corners = [(m, m), (width - bg_size - m, m), (m, height - bg_size - m),
               (width - bg_size - m, height - bg_size - m)]
    for (x, y), p in zip(corners, background):
        canvas[y:y + bg_size, x:x + bg_size] = face_tile(p, bg_size)
    x, y = (width - main_size) // 2, (height - main_size) // 2
    canvas[y:y + main_size, x:x + main_size] = face_tile(main, main_size)
    return canvas


def make_demo_video(scenes: Sequence[Sequence[Union[str, Path]]], out_path: Union[str, Path],
                    seconds_per_scene: float = 2.0, fps: int = 10, cols: int = 3,
                    cell: int = 200, seed: int = 0) -> Path:
    """Write an MJPG .avi where each scene is a group photo shown for a few seconds
    (with slight jitter + noise so consecutive frames differ like a real camera)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = max(1, max(math.ceil(len(s) / cols) for s in scenes))
    frames = [make_group_photo(s, cols=cols, cell=cell, rows=rows) for s in scenes]
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write video {out_path}")
    rng = np.random.default_rng(seed)
    try:
        for base in frames:
            for _ in range(int(seconds_per_scene * fps)):
                dx, dy = rng.integers(-4, 5, size=2)
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                frame = cv2.warpAffine(base, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                noise = rng.normal(0, 3, frame.shape).astype(np.int16)
                writer.write(np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    finally:
        writer.release()
    return out_path
