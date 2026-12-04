"""Estimate broadcast camera pan between frames, so motion is measured on the pitch, not the screen.

The broadcast camera follows the ball. Without compensation a dribbling
player and the ball stay near the middle of the screen, so "the ball moved"
is never true. Phase correlation on a small greyscale copy of each frame
gives the global image shift (dominated by the grass, lines and boards);
subtracting the accumulated shift turns screen positions into positions in a
fixed, pitch-attached frame (good for pans; zoom is handled by scaling with
player height).
"""

from __future__ import annotations

import numpy as np
from PIL import Image


class CameraMotion:
    def __init__(self, work_width: int = 320, min_response: float = 0.05, max_shift_frac: float = 0.25) -> None:
        self.work_width = work_width
        self.min_response = min_response
        self.max_shift_frac = max_shift_frac
        self.offset = np.zeros(2)  # accumulated content shift, full-resolution pixels
        self._prev: np.ndarray | None = None
        self._prev_size: tuple[int, int] | None = None
        self._window: np.ndarray | None = None
        try:
            import cv2

            self._cv2 = cv2
        except ImportError:  # pragma: no cover - cv2 ships with the football extra
            self._cv2 = None

    def update(self, image: Image.Image) -> tuple[float, float]:
        """Feed the next frame; returns the accumulated shift (x, y) in pixels."""
        if self._cv2 is None:
            return 0.0, 0.0
        scale = image.width / self.work_width
        small = image.convert("L").resize((self.work_width, max(1, round(image.height / scale))))
        cur = np.asarray(small, dtype=np.float32)
        if self._prev is not None and self._prev.shape == cur.shape and image.size == self._prev_size:
            if self._window is None or self._window.shape != cur.shape[::-1]:
                self._window = self._cv2.createHanningWindow(cur.shape[::-1], self._cv2.CV_32F)
            (dx, dy), response = self._cv2.phaseCorrelate(self._prev, cur, self._window)
            limit = self.max_shift_frac * self.work_width
            if response >= self.min_response and abs(dx) < limit and abs(dy) < limit:
                self.offset += np.array([dx, dy]) * scale
        self._prev, self._prev_size = cur, image.size
        return float(self.offset[0]), float(self.offset[1])
