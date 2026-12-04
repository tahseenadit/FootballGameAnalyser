"""Pick the ball each frame, bridge short gaps, and estimate its speed."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import GroundMapper
from .types import Detection


@dataclass
class BallState:
    t: float
    pixel: tuple[float, float]
    ground: tuple[float, float]
    speed_mps: float
    observed: bool  # False = position held/extrapolated across a short gap


class BallTracker:
    def __init__(self, max_gap_s: float = 1.0, max_speed_mps: float = 40.0, speed_smoothing: float = 0.5):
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
            return None
        if self.last is None:
            return max(balls, key=lambda d: d.conf)

        def plausible(d: Detection) -> bool:
            g = mapper.to_ground(d.center)
            dist = math.dist(g, self.last.ground)
            return dist <= self.max_speed_mps * max(t - self.last.t, 1e-3) + 1.0

        candidates = [d for d in balls if plausible(d)]
        if not candidates:
            return None
        return min(candidates, key=lambda d: math.dist(mapper.to_ground(d.center), self.last.ground))
