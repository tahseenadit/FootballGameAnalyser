"""Draw tracks and live event labels on frames; write events as WebVTT / JSON.

WebVTT lets a web app show the labels on top of any HTML5 or embedded player,
synced to playback time, without re-encoding the video.
"""

from __future__ import annotations

import json
from typing import Iterable

from PIL import Image, ImageDraw

from .events import Event
from .types import Detection


def draw_frame(
    image: Image.Image,
    players: list[tuple[Detection, str | None]],
    ball_px: tuple[float, float] | None,
    labels: list[str],
    team_color,
    holder_id: int | None = None,
) -> Image.Image:
    img = image.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    for det, team in players:
        col = team_color(team)
        width = 4 if det.track_id is not None and det.track_id == holder_id else 2
        d.rectangle(det.bbox, outline=col, width=width)
        tag = f"{team or '?'}#{det.track_id}" if det.track_id is not None else (team or "?")
        d.text((det.bbox[0], det.bbox[1] - 12), tag, fill=col)
    if ball_px is not None:
        x, y = ball_px
        d.ellipse((x - 7, y - 7, x + 7, y + 7), outline=(255, 255, 255), width=3)
    for i, text in enumerate(labels[-3:]):
        y = 12 + i * 30
        tw = d.textlength(text) if hasattr(d, "textlength") else 8 * len(text)
        d.rectangle((10, y - 4, 22 + tw, y + 20), fill=(0, 0, 0))
        d.text((16, y), text, fill=(255, 255, 255))
    return img


def _ts(t: float) -> str:
    h, rem = divmod(max(t, 0.0), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def to_webvtt(events: Iterable[Event], display_s: float = 2.5) -> str:
    lines = ["WEBVTT", ""]
    for i, e in enumerate(events, 1):
        lines += [str(i), f"{_ts(e.t)} --> {_ts(e.t + display_s)}", e.text, ""]
    return "\n".join(lines)


def to_json(events: Iterable[Event]) -> str:
    return json.dumps([e.to_dict() for e in events], indent=2)


class VideoWriter:
    """Lazy OpenCV writer (size is taken from the first frame)."""

    def __init__(self, path: str, fps: float) -> None:
        self.path, self.fps, self._w = path, fps, None

    def write(self, img: Image.Image) -> None:
        import cv2
        import numpy as np

        if self._w is None:
            self._w = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, img.size)
        self._w.write(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._w is not None:
            self._w.release()
