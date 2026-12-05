"""Notebook helpers: webcam capture (Colab browser camera, or a local OpenCV window)
and inline image display. Work in Google Colab and in local Jupyter / VS Code."""
from __future__ import annotations

import os
from base64 import b64decode
from typing import Optional

import numpy as np

_TAKE_PHOTO_JS = """
async function takePhoto(quality) {
  const div = document.createElement('div');
  const capture = document.createElement('button');
  capture.textContent = 'Capture';
  capture.style.cssText = 'font-size:16px;padding:6px 18px;margin:6px 0;';
  div.appendChild(capture);
  const video = document.createElement('video');
  video.style.display = 'block';
  const stream = await navigator.mediaDevices.getUserMedia({video: true});
  document.body.appendChild(div);
  div.appendChild(video);
  video.srcObject = stream;
  await video.play();
  google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
  await new Promise((resolve) => capture.onclick = resolve);
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  stream.getVideoTracks()[0].stop();
  div.remove();
  return canvas.toDataURL('image/jpeg', quality);
}
"""


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def take_photo(filename: str = "photo.jpg", quality: float = 0.9, camera: int = 0) -> str:
    """Take a webcam photo, save it as JPEG and return its path.
    Colab: a camera preview with a 'Capture' button appears in the notebook.
    Local: a camera window opens - press SPACE to capture, ESC to cancel."""
    if not in_colab():
        return _take_photo_local(filename, camera)
    from google.colab.output import eval_js
    from IPython.display import Javascript, display
    display(Javascript(_TAKE_PHOTO_JS))
    data = eval_js(f"takePhoto({quality})")
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
    with open(filename, "wb") as fh:
        fh.write(b64decode(data.split(",", 1)[1]))
    return filename


def _take_photo_local(filename: str, camera: int = 0) -> str:
    import cv2
    from .imaging import save_image
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera}")
    title = "SPACE = capture, ESC = cancel"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("The camera returned no image")
            cv2.imshow(title, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:                    # SPACE
                return str(save_image(filename, frame))
            if key == 27:                    # ESC
                raise KeyboardInterrupt("photo capture cancelled")
    finally:
        cap.release()
        cv2.destroyWindow(title)
        cv2.waitKey(1)


def show(img_bgr: np.ndarray, title: Optional[str] = None, width: float = 12) -> None:
    """Display a BGR image inline with matplotlib."""
    import matplotlib.pyplot as plt
    h, w = img_bgr.shape[:2]
    plt.figure(figsize=(width, width * h / max(w, 1)))
    plt.imshow(img_bgr[..., ::-1])
    plt.axis("off")
    if title:
        plt.title(title)
    plt.show()
