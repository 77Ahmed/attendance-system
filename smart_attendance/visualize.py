"""Draw recognition results on an image."""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

# BGR colours
COLORS = {
    "present": (70, 190, 60),    # green
    "late": (0, 165, 255),       # orange
    "known": (70, 190, 60),
    "unknown": (50, 50, 220),    # red
    "small": (150, 150, 150),    # grey
}


def _label(img, text, x, y, color, scale, thick, above=True):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    H, W = img.shape[:2]
    x = int(min(max(0, x), max(0, W - tw - 6)))
    if above:
        y0 = y - th - base - 6
        if y0 < 0:          # no room above: put it inside the box top
            y0 = y + 2
    else:
        y0 = min(y + 2, H - th - base - 4)
    cv2.rectangle(img, (x, y0), (x + tw + 6, y0 + th + base + 4), color, -1)
    cv2.putText(img, text, (x + 3, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), thick, cv2.LINE_AA)


def annotate(image: np.ndarray, recognitions: Iterable, show_score: bool = True) -> np.ndarray:
    out = image.copy()
    for r in recognitions:
        x, y, w, h = r.face.box
        scale = float(np.clip(w / 180.0, 0.35, 1.0))
        thick = 1 if scale < 0.6 else 2
        if r.note:
            color, top, bottom = COLORS["small"], r.note, None
        elif r.student_id:
            color = COLORS.get(r.status or "known", COLORS["known"])
            top = r.name or r.student_id
            bottom = " ".join(p for p in (r.status or "", f"{r.score:.2f}" if show_score else "") if p)
        else:
            color, top = COLORS["unknown"], "Unknown"
            bottom = f"{r.score:.2f}" if show_score else None
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thick + 1)
        _label(out, top, x, y, color, scale, thick, above=True)
        if bottom:
            _label(out, bottom, x, y + h, color, scale * 0.9, thick, above=False)
    return out
