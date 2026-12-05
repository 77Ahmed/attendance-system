"""Download and cache the ONNX face models (from the OpenCV Model Zoo)."""
from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List

MODELS: Dict[str, dict] = {
    "yunet": {
        "file": "face_detection_yunet_2023mar.onnx",
        "subdir": "face_detection_yunet",
        "hf_repo": "opencv/face_detection_yunet",
        "min_bytes": 100_000,
    },
    "sface": {
        "file": "face_recognition_sface_2021dec.onnx",
        "subdir": "face_recognition_sface",
        "hf_repo": "opencv/face_recognition_sface",
        "min_bytes": 10_000_000,
    },
}


def _urls(spec: dict) -> List[str]:
    f, sub = spec["file"], spec["subdir"]
    return [
        f"https://github.com/opencv/opencv_zoo/raw/main/models/{sub}/{f}",
        f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{sub}/{f}",
        f"https://huggingface.co/{spec['hf_repo']}/resolve/main/{f}",
    ]


def _looks_valid(path: Path, min_bytes: int) -> bool:
    """Reject missing/truncated files and Git-LFS pointer files."""
    if not path.exists() or path.stat().st_size < min_bytes:
        return False
    with open(path, "rb") as fh:
        return not fh.read(64).startswith(b"version https://git-lfs")


def _download(url: str, dest: Path, timeout: int = 120) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "smart-attendance/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh)


def ensure_model(name: str, models_dir: Path) -> Path:
    """Return the local path of model `name`, downloading it if needed."""
    spec = MODELS[name]
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / spec["file"]
    if _looks_valid(path, spec["min_bytes"]):
        return path

    tmp = path.with_name(path.name + ".part")
    errors = []
    for url in _urls(spec):
        try:
            _download(url, tmp)
            if _looks_valid(tmp, spec["min_bytes"]):
                tmp.replace(path)
                return path
            errors.append(f"{url}: file too small or a Git-LFS pointer")
        except Exception as exc:  # network errors, HTTP errors, timeouts
            errors.append(f"{url}: {exc}")
        finally:
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"Could not download model '{name}':\n  " + "\n  ".join(errors))


def ensure_all(models_dir: Path) -> Dict[str, Path]:
    return {name: ensure_model(name, models_dir) for name in MODELS}
