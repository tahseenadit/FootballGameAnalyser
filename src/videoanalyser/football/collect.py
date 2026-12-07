"""Collect training windows while you watch: the ball window of frames where the ball was found
on its path becomes a labelled training image for the wider ball model (see ``train.py``).

Each sample is the 2x-enlarged ball window (as the detector saw it) with YOLO labels:
class 0 = player (boxes clipped to the window), class 1 = ball. Only frames where the ball
was seen with a confident detection on its predicted path are kept, so the labels are the
pipeline's surest answers; every ``val_every``-th sample goes to the validation split.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from PIL import Image

from .types import Detection

log = logging.getLogger(__name__)

NAMES = {0: "player", 1: "ball"}


def write_data_yaml(root: Path) -> Path:
    path = root / "data.yaml"
    if not path.exists():
        path.write_text(f"path: {root.resolve()}\ntrain: images/train\nval: images/val\n"
                        "names:\n  0: player\n  1: ball\n")
    return path


class Collector:
    def __init__(self, root: str | Path, every_s: float = 1.0, min_conf: float = 0.25, val_every: int = 10,
                 zoom: float = 2.0) -> None:
        self.root = Path(root).expanduser()
        for split in ("train", "val"):
            (self.root / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.root / "labels" / split).mkdir(parents=True, exist_ok=True)
        write_data_yaml(self.root)
        self.every_s, self.min_conf, self.val_every, self.zoom = every_s, min_conf, val_every, zoom
        self._last_t = -1e9
        self.saved = sum(1 for _ in (self.root / "images").rglob("*.jpg"))
        self._session = time.strftime("%Y%m%d-%H%M%S")

    def maybe_add(self, image: Image.Image, t: float, window: tuple[int, int, int, int] | None,
                  ball_xy: tuple[float, float] | None, ball_seen: bool, detections: list[Detection]) -> bool:
        """Save this frame's ball window if the ball was confidently found on its path in it."""
        if window is None or not ball_seen or ball_xy is None or t - self._last_t < self.every_s:
            return False
        x0, y0, x1, y1 = window
        near = 0.05 * (x1 - x0)  # the tracker may smooth the position a little
        balls = sorted((d for d in detections if d.cls == "ball" and d.conf >= self.min_conf
                        and x0 <= d.center[0] < x1 and y0 <= d.center[1] < y1
                        and abs(d.center[0] - ball_xy[0]) <= near and abs(d.center[1] - ball_xy[1]) <= near),
                       key=lambda d: -d.conf)
        if not balls:  # the tracker's ball was not a confident detection in the window this frame
            return False
        side = x1 - x0
        out = round(side * self.zoom)
        rows = []
        for d in [*(p for p in detections if p.is_player), balls[0]]:
            bx0, by0, bx1, by1 = max(d.bbox[0], x0), max(d.bbox[1], y0), min(d.bbox[2], x1), min(d.bbox[3], y1)
            if bx1 - bx0 < 2 or by1 - by0 < 2:
                continue
            if d.is_player and (bx1 - bx0) * (by1 - by0) < 0.3 * (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]):
                continue  # mostly outside the window: a sliver would teach the wrong shape
            cls = 1 if d.cls == "ball" else 0
            rows.append(f"{cls} {((bx0 + bx1) / 2 - x0) / side:.6f} {((by0 + by1) / 2 - y0) / side:.6f} "
                        f"{(bx1 - bx0) / side:.6f} {(by1 - by0) / side:.6f}")
        split = "val" if self.saved % self.val_every == self.val_every - 1 else "train"
        name = f"{self._session}-{self.saved:06d}"
        image.crop(window).resize((out, out), Image.BICUBIC).save(self.root / "images" / split / f"{name}.jpg",
                                                                  quality=92)
        (self.root / "labels" / split / f"{name}.txt").write_text("\n".join(rows) + "\n")
        self.saved += 1
        self._last_t = t
        return True
