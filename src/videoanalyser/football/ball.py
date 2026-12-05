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


@dataclass
class BallState:
    t: float
    pixel: tuple[float, float]
    ground: tuple[float, float]
    speed_mps: float
    observed: bool  # False = position held/extrapolated across a short gap


class BallTracker:
    def __init__(self, max_gap_s: float = 1.0, max_speed_mps: float = 40.0, speed_smoothing: float = 0.5,
                 confirm_frames: int = 1):
        # >1: a ball found from scratch must be seen this many frames in a row (fewer false balls,
        # but labels start later after every loss). Default 1: the pitch mask already removes
        # stadium objects, and instant labels matter more.
        self.confirm_frames = confirm_frames
        self._pending: list[tuple[float, tuple[float, float]]] = []  # (t, ground) of an unconfirmed new ball
        self.max_gap_s = max_gap_s
        self.max_speed_mps = max_speed_mps  # faster jumps are treated as false detections
        self.speed_smoothing = speed_smoothing
        self.last: BallState | None = None
        self._last_obs_t: float | None = None
        self._vel = (0.0, 0.0)

    def update(self, t: float, detections: list[Detection], mapper: GroundMapper) -> BallState | None:
        balls = [d for d in detections if d.cls == "ball"]
        best = self._choose(t, balls, mapper)
        if best is not None:
            px = best.center
            g = mapper.to_ground(px)
            speed = 0.0
            if self.last is not None and t > self.last.t:
                dt = t - self.last.t
                vx, vy = (g[0] - self.last.ground[0]) / dt, (g[1] - self.last.ground[1]) / dt
                a = self.speed_smoothing
                self._vel = (a * vx + (1 - a) * self._vel[0], a * vy + (1 - a) * self._vel[1])
                speed = math.hypot(*self._vel)
            self.last = BallState(t, px, g, speed, True)
            self._last_obs_t = t
            return self.last
        # Not seen: keep last position for short gaps (occlusion, motion blur).
        if self.last is not None and self._last_obs_t is not None and t - self._last_obs_t <= self.max_gap_s:
            self.last = BallState(t, self.last.pixel, self.last.ground, self.last.speed_mps, False)
            return self.last
        self.last = None
        self._vel = (0.0, 0.0)
        return None

    def _choose(self, t: float, balls: list[Detection], mapper: GroundMapper) -> Detection | None:
        if not balls:
            self._pending = []
            return None
        if self.last is None:
            return self._acquire(t, balls, mapper)

        def plausible(d: Detection) -> bool:
            g = mapper.to_ground(d.center)
            dist = math.dist(g, self.last.ground)
            return dist <= self.max_speed_mps * max(t - self.last.t, 1e-3) + 1.0

        candidates = [d for d in balls if plausible(d)]
        if not candidates:
            return None
        return min(candidates, key=lambda d: math.dist(mapper.to_ground(d.center), self.last.ground))

    def _acquire(self, t: float, balls: list[Detection], mapper: GroundMapper) -> Detection | None:
        """No ball yet: a one-frame blip (a head, a sock, something in the crowd) must not
        become the ball. Accept a candidate only once it is seen in ``confirm_frames``
        frames in a row at positions a ball could move between."""
        if self.confirm_frames <= 1:
            return max(balls, key=lambda d: d.conf)
        if self._pending:
            pt, pg = self._pending[-1]
            reach = self.max_speed_mps * max(t - pt, 1e-3) + 1.0
            near = [d for d in balls if math.dist(mapper.to_ground(d.center), pg) <= reach]
            if near:
                d = min(near, key=lambda d: math.dist(mapper.to_ground(d.center), pg))
                self._pending.append((t, mapper.to_ground(d.center)))
                if len(self._pending) >= self.confirm_frames:
                    self._pending = []
                    return d
                return None
        d = max(balls, key=lambda d: d.conf)
        self._pending = [(t, mapper.to_ground(d.center))]
        return None
