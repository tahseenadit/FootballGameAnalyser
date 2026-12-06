"""Pick the ball each frame, bridge short gaps, and estimate its speed."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .geometry import GroundMapper
from .types import Detection


def grass_ratio(image: Image.Image, det: Detection, pad: float = 1.5) -> float:
    """Share of grass-green pixels in a window around ``det`` (the ball itself is tiny)."""
    x1, y1, x2, y2 = det.bbox
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    box = (
        max(int(x1 - pad * w), 0),
        max(int(y1 - pad * h), 0),
        min(int(x2 + pad * w), image.width),
        min(int(y2 + pad * h), image.height),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        return 0.0
    hsv = np.asarray(image.crop(box).convert("HSV"), dtype=np.float32).reshape(-1, 3)
    hue = hsv[:, 0] * 360 / 255
    return float(((hue > 60) & (hue < 170) & (hsv[:, 1] > 50) & (hsv[:, 2] > 40)).mean())


def pitch_mask(image: Image.Image, width: int = 192) -> tuple[np.ndarray, float] | None:
    """Where the pitch is: the biggest grass-green region, with players and lines filled in.

    Returns (mask at reduced size, scale from full-size pixels to mask pixels), or
    None when there is too little grass to tell (close-ups, replays, crowd shots).
    The crowd, stands and ad boards are outside the mask.
    """
    import cv2

    scale = width / image.width
    small = image.resize((width, max(1, round(image.height * scale))), Image.NEAREST)
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32)
    hue = hsv[..., 0] * 360 / 255
    green = ((hue > 60) & (hue < 170) & (hsv[..., 1] > 50) & (hsv[..., 2] > 40)).astype(np.uint8)
    if green.mean() < 0.15:
        return None
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))  # players, lines
    n, labels, stats, _ = cv2.connectedComponentsWithStats(green, connectivity=8)
    if n <= 1:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = cv2.findNonZero((labels == biggest).astype(np.uint8))
    mask = np.zeros_like(green)
    cv2.fillPoly(mask, [cv2.convexHull(pts)], 1)  # fills players and the ball itself
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))  # a ball on the touchline still counts
    return mask, scale


def on_pitch(pitch: tuple[np.ndarray, float] | None, det: Detection) -> bool:
    if pitch is None:
        return True
    mask, scale = pitch
    x, y = det.center
    i, j = int(y * scale), int(x * scale)
    return 0 <= i < mask.shape[0] and 0 <= j < mask.shape[1] and bool(mask[i, j])


def plausible_ball(
    image: Image.Image,
    det: Detection,
    player_height_px: float | None,
    min_grass: float = 0.5,
    size_range: tuple[float, float] = (0.03, 0.3),
    pitch: tuple[np.ndarray, float] | None = None,
) -> bool:
    """Reject ball-like false positives: things off the pitch (ad boards, crowd)
    and blobs too big or too small for a ball next to the players (shoes, heads).

    A ball is ~0.22 m, i.e. ~0.12 of a player's height; motion blur makes it
    look bigger, hence the generous range.
    """
    if player_height_px:
        size = max(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1])
        lo, hi = size_range
        if not lo * player_height_px <= size <= hi * player_height_px:
            return False
    if not on_pitch(pitch, det):  # crowd, stands, ad boards, lights
        return False
    return grass_ratio(image, det) >= min_grass


def _coast(dt: float, tau: float) -> float:
    """Distance factor of a ball that keeps its velocity but slows down with time constant tau."""
    return tau * (1.0 - math.exp(-max(dt, 0.0) / tau)) if tau > 0 else max(dt, 0.0)


@dataclass(frozen=True)
class BallPath:
    """Where the ball was last seen and how it was moving (frame pixels, pixels per second)."""

    t: float
    pixel: tuple[float, float]
    vel: tuple[float, float]
    coast_s: float

    def at(self, t: float) -> tuple[float, float]:
        k = _coast(t - self.t, self.coast_s)
        return self.pixel[0] + self.vel[0] * k, self.pixel[1] + self.vel[1] * k


@dataclass
class BallState:
    t: float
    pixel: tuple[float, float]
    ground: tuple[float, float]
    speed_mps: float
    observed: bool  # False = stand-in moved along the ball's path across a short gap
    path: BallPath | None = None  # last sighting + velocity: where to look next


class BallTracker:
    """Follows one ball along its path.

    * Seen: the candidate closest to where the path predicts, within a gate of ``gate_m``
      that grows by ``gate_grow_mps`` per second since the last sighting. A far-away
      ball-like thing cannot take over while the real ball is being followed.
    * Not seen: a stand-in keeps moving in the ball's last direction, slowing down
      (``coast_s``), for up to ``max_gap_s``. Then the ball is lost and the most confident
      candidate anywhere starts a new path.
    """

    def __init__(self, max_gap_s: float = 1.0, coast_s: float = 0.5, gate_m: float = 2.0,
                 gate_grow_mps: float = 25.0, smoothing: float = 0.5):
        self.max_gap_s, self.coast_s = max_gap_s, coast_s
        self.gate_m, self.gate_grow_mps = gate_m, gate_grow_mps
        self.smoothing = smoothing
        self.last: BallState | None = None
        self._obs: BallState | None = None  # last real sighting
        self._vel_px = (0.0, 0.0)
        self._vel_g = (0.0, 0.0)

    @property
    def path(self) -> BallPath | None:
        if self._obs is None:
            return None
        return BallPath(self._obs.t, self._obs.pixel, self._vel_px, self.coast_s)

    def update(self, t: float, detections: list[Detection], mapper: GroundMapper) -> BallState | None:
        balls = [d for d in detections if d.cls == "ball"]
        path = self.path
        if path is not None and t - path.t > self.max_gap_s:
            self._reset()
            path = None
        if path is None:
            best = max(balls, key=lambda d: d.conf) if balls else None
        else:
            want = mapper.to_ground(path.at(t))
            reach = self.gate_m + self.gate_grow_mps * max(t - path.t, 0.0)
            near = [(math.dist(mapper.to_ground(d.center), want), d) for d in balls]
            near = [x for x in near if x[0] <= reach]
            best = min(near, key=lambda x: x[0])[1] if near else None
        if best is None:
            if path is None:
                self.last = None
                return None
            px = path.at(t)
            self.last = BallState(t, px, mapper.to_ground(px), math.hypot(*self._vel_g), False, path)
            return self.last
        px, g = best.center, mapper.to_ground(best.center)
        if self._obs is not None and t > self._obs.t:
            dt, a = t - self._obs.t, self.smoothing
            vp = ((px[0] - self._obs.pixel[0]) / dt, (px[1] - self._obs.pixel[1]) / dt)
            vg = ((g[0] - self._obs.ground[0]) / dt, (g[1] - self._obs.ground[1]) / dt)
            self._vel_px = (a * vp[0] + (1 - a) * self._vel_px[0], a * vp[1] + (1 - a) * self._vel_px[1])
            self._vel_g = (a * vg[0] + (1 - a) * self._vel_g[0], a * vg[1] + (1 - a) * self._vel_g[1])
        self._obs = BallState(t, px, g, math.hypot(*self._vel_g), True)
        self.last = BallState(t, px, g, self._obs.speed_mps, True, self.path)
        return self.last

    def _reset(self) -> None:
        self._obs, self.last = None, None
        self._vel_px, self._vel_g = (0.0, 0.0), (0.0, 0.0)
