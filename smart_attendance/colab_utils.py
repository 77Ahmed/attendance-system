"""Google Colab helpers: webcam capture through the browser and inline image display."""
from __future__ import annotations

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


def take_photo(filename: str = "photo.jpg", quality: float = 0.9) -> str:
    """Open the webcam in the notebook, wait for 'Capture', save a JPEG and return its path."""
    from google.colab.output import eval_js
    from IPython.display import Javascript, display
    display(Javascript(_TAKE_PHOTO_JS))
    data = eval_js(f"takePhoto({quality})")
    with open(filename, "wb") as fh:
        fh.write(b64decode(data.split(",", 1)[1]))
    return filename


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
