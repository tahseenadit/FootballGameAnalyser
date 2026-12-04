"""Pixel -> ground coordinates.

Two modes:

* ``homography`` given (3x3, image pixels -> pitch metres): exact for a static
  camera, e.g. computed with ``cv2.findHomography`` from 4+ known pitch points.
* otherwise: scale by the median player height on screen. Not a true pitch
  position, but distances become roughly metric and stay comparable when a
  broadcast camera zooms. Positions are still in the moving camera frame, so
  speeds include camera pan; keep thresholds conservative or add camera-motion
  compensation (see README).
"""

from __future__ import annotations

import statistics

import numpy as np

from .types import Detection


class GroundMapper:
    def __init__(self, homography: np.ndarray | None = None, player_height_m: float = 1.8, smoothing: float = 0.2):
        self.H = None if homography is None else np.asarray(homography, dtype=float)
        self.player_height_m = player_height_m
        self.smoothing = smoothing
        self.px_per_m: float | None = None
        self.offset = (0.0, 0.0)  # accumulated camera pan (content shift, px); see camera.py

    @classmethod
    def from_points(cls, image_pts, pitch_pts_m, **kw) -> "GroundMapper":
        import cv2

        H, _ = cv2.findHomography(np.asarray(image_pts, float), np.asarray(pitch_pts_m, float))
        return cls(H, **kw)

    def update_scale(self, detections: list[Detection]) -> None:
        if self.H is not None:
            return
        heights = [d.height for d in detections if d.is_player or d.cls == "referee"]
        if not heights:
            return
        px_per_m = statistics.median(heights) / self.player_height_m
        if self.px_per_m is None:
            self.px_per_m = px_per_m
        else:
            self.px_per_m += self.smoothing * (px_per_m - self.px_per_m)

    def to_ground(self, xy: tuple[float, float]) -> tuple[float, float]:
        if self.H is not None:
            v = self.H @ np.array([xy[0], xy[1], 1.0])
            return float(v[0] / v[2]), float(v[1] / v[2])
        s = self.px_per_m or 1.0
        return (xy[0] - self.offset[0]) / s, (xy[1] - self.offset[1]) / s

    @property
    def ready(self) -> bool:
        return self.H is not None or self.px_per_m is not None
