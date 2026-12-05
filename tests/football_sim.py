"""Tiny synthetic match: coloured player boxes on grass + a scripted ball, 10 FPS.

Script (team A = red, team B = blue, #9 = yellow referee; 50 px = 1 m):
  0.0-2.0 s  A#1 holds the ball
  2.0-4.0 s  A#1 carries it 4 m              -> dribble
  4.0-4.6 s  ball flies 8 m to A#2           -> pass 1 -> 2
  4.6-6.0 s  A#2 holds
  6.0-8.0 s  B#5 takes it and keeps it       -> interception 2 -> 5
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from videoanalyser.football.types import Detection

W, H, FPS, PH, PW = 1280, 720, 10, 90, 34  # player height/width in px
SHIRTS = {"A": (200, 30, 30), "B": (30, 60, 200), "R": (230, 220, 40)}
Y = 600  # feet line


def lerp(a, b, u):
    return a + (b - a) * min(max(u, 0.0), 1.0)


def positions(t: float) -> tuple[dict[int, tuple[str, float, float]], tuple[float, float]]:
    """(track_id -> (team, foot_x, foot_y)), ball centre."""
    p1x = lerp(200, 400, (t - 2.0) / 2.0)
    b5x = lerp(1100, 860, (t - 5.0) / 1.0)
    players = {
        1: ("A", p1x, Y), 2: ("A", 800, Y), 3: ("A", 300, 350), 4: ("A", 600, 300),
        5: ("B", b5x, Y), 6: ("B", 1000, 300), 7: ("B", 150, 250), 8: ("B", 700, 450),
        9: ("R", 500, 200),
    }
    if t < 4.0:
        ball = (p1x + 12, Y - 5)
    elif t < 4.6:
        ball = (lerp(412, 812, (t - 4.0) / 0.6), Y - 5)
    elif t < 6.0:
        ball = (812, Y - 5)
    else:
        ball = (players[5][1] - 12, Y - 5)
    return players, ball


def frame_at(t: float):
    players, (bx, by) = positions(t)
    img = Image.new("RGB", (W, H), (40, 140, 50))
    d = ImageDraw.Draw(img)
    dets = []
    for tid, (team, fx, fy) in players.items():
        x1, y1, x2, y2 = fx - PW / 2, fy - PH, fx + PW / 2, fy
        d.rectangle((x1, y1, x2, y1 + PH * 0.55), fill=SHIRTS[team])
        d.rectangle((x1, y1 + PH * 0.55, x2, y2), fill=(240, 240, 240))
        dets.append(Detection("player", (x1, y1, x2, y2), 0.9, tid))
    d.ellipse((bx - 6, by - 6, bx + 6, by + 6), fill=(255, 255, 255))
    dets.append(Detection("ball", (bx - 6, by - 6, bx + 6, by + 6), 0.6, None))
    return np.asarray(img), dets


class SimSource:
    def __init__(self, seconds: float = 8.0):
        self.seconds = seconds

    def __iter__(self):
        for i in range(int(self.seconds * FPS)):
            t = i / FPS
            yield t, frame_at(t)[0]


class SimDetector:
    """Returns ground-truth detections for the frame's timestamp (stands in for YOLO+ByteTrack)."""

    def detect(self, frame):
        return frame_at(frame.timestamp)[1]


# ----------------------------------------------------------------- panning camera
_WORLD = None


def _world():
    """Wide textured pitch (stripes + noise) so camera motion can be measured."""
    global _WORLD
    if _WORLD is None:
        rng = np.random.default_rng(1)
        ww = W + 1200
        x = np.arange(ww)
        stripe = ((x // 80) % 2)[None, :, None]
        base = np.where(stripe, np.array([40, 140, 50]), np.array([34, 120, 44])).astype(np.int16)
        img = np.broadcast_to(base, (H, ww, 3)).copy()
        img += rng.integers(-12, 13, (H, ww, 1))
        img[:60] = rng.integers(40, 220, (60, ww, 3))  # crowd / boards along the top
        _WORLD = np.clip(img, 0, 255).astype(np.uint8)
    return _WORLD


def pan_at(t: float) -> float:
    """Camera follows the ball: screen x = world x - pan, ball kept at screen centre."""
    return positions(t)[1][0] - W / 2


def frame_at_panning(t: float):
    players, (bx, by) = positions(t)
    pan = pan_at(t)
    x0 = int(round(600 + pan))  # world image has 600 px margin on the left
    img = Image.fromarray(_world()[:, x0 : x0 + W].copy())
    d = ImageDraw.Draw(img)
    dets = []
    for tid, (team, fx, fy) in players.items():
        sx = fx - (x0 - 600)
        x1, y1, x2, y2 = sx - PW / 2, fy - PH, sx + PW / 2, fy
        d.rectangle((x1, y1, x2, y1 + PH * 0.55), fill=SHIRTS[team])
        d.rectangle((x1, y1 + PH * 0.55, x2, y2), fill=(240, 240, 240))
        if x2 > 0 and x1 < W:  # a real detector only sees players on screen
            dets.append(Detection("player", (max(x1, 0), y1, min(x2, W), y2), 0.9, tid))
    sbx = bx - (x0 - 600)
    d.ellipse((sbx - 6, by - 6, sbx + 6, by + 6), fill=(255, 255, 255))
    dets.append(Detection("ball", (sbx - 6, by - 6, sbx + 6, by + 6), 0.6, None))
    return np.asarray(img), dets


class PanningSource(SimSource):
    def __iter__(self):
        for i in range(int(self.seconds * FPS)):
            t = i / FPS
            yield t, frame_at_panning(t)[0]


class PanningDetector:
    def detect(self, frame):
        return frame_at_panning(frame.timestamp)[1]
