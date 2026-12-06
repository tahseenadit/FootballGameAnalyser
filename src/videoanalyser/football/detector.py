"""yolo11n: players on the whole frame, the ball in a 2x zoom window on its path.

In broadcast footage the ball is ~5-8 px wide at 1280 px, too small for yolo11n:
on test frames it scored 0.17 or was not found at all, while ball-like things
(stadium objects, ad boards) scored about as high. Enlarging a small window around
where the ball should be by 2x lifts the real ball to ~0.5. Brightening or
sharpening the frame did not help.

Each frame, while the ball is being followed:

* the whole frame at 640 px -> players (tracked by ByteTrack, so ids stay stable);
* a window of a quarter of the frame width (320 px of 1280), centred where the ball's
  path predicts it, enlarged 2x to 640 px -> ball candidates.

They go to the model as two calls (batched, the frame would be padded to a square).
When the ball is lost (no path), the pitch is
searched with the same 2x zoom: it is cut into windows-sized tiles (only tiles that are
mostly pitch), and a few tiles are searched per frame alongside the players, so a
full sweep takes a few frames and each frame costs about as much as one 1280 px pass.
A whole-frame pass at 1280 px could not see the ball at all on a test frame.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from ..frames import Frame
from .types import Detection

log = logging.getLogger(__name__)


def _available() -> dict[str, bool]:
    try:
        import torch
    except ImportError:  # pragma: no cover - ultralytics always brings torch
        return {"cuda": False, "mps": False}
    mps = getattr(torch.backends, "mps", None)
    return {"cuda": torch.cuda.is_available(), "mps": bool(mps and mps.is_available())}


def resolve_device(requested: str | None, available: dict[str, bool] | None = None) -> str:
    """Pick a device that exists: CUDA GPU, then Apple Silicon (mps), then CPU.

    An explicit request for hardware that is not there falls back to the best
    available device with a warning, instead of failing on every frame.
    """
    have = available if available is not None else _available()
    best = "0" if have["cuda"] else "mps" if have["mps"] else "cpu"
    if requested is None or str(requested).lower() in ("", "auto"):
        return best
    req = str(requested).lower()
    wants_cuda = req.startswith("cuda") or req.replace(",", "").isdigit()
    if (wants_cuda and not have["cuda"]) or (req == "mps" and not have["mps"]):
        log.warning("device %r is not available here; using %r instead", requested, best)
        return best
    return str(requested)


_NAME_MAP = {
    "person": "player",
    "player": "player",
    "goalkeeper": "goalkeeper",
    "referee": "referee",
    "sports ball": "ball",
    "ball": "ball",
    "football": "ball",
}


class Detector(Protocol):
    def detect(self, frame: Frame) -> list[Detection]: ...


def _precision_kwargs(half: bool) -> dict:
    """FP16 flag for predict(): ultralytics >= 8.4 calls it quantize=16, older versions half=True."""
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16} if half else {}
    except ImportError:  # pragma: no cover
        pass
    return {"half": half}


def zoom_window(center: tuple[float, float], w: int, h: int, size: int) -> tuple[int, int, int, int]:
    """Square window of ``size`` px centred on ``center``, kept inside the frame."""
    size = max(1, min(size, w, h))
    x0 = int(round(min(max(center[0] - size / 2, 0), w - size)))
    y0 = int(round(min(max(center[1] - size / 2, 0), h - size)))
    return x0, y0, x0 + size, y0 + size


@dataclass
class Prepared:
    """A frame ready for the model: pixels, ball windows (frame px) and their enlarged crops."""

    frame: Frame
    bgr: np.ndarray
    windows: list[tuple[int, int, int, int]]
    crops: list[np.ndarray]
    mode: str  # "zoom" (following the path) or "search" (sweeping tiles)


class ZoomDetector:
    """yolo11n + ByteTrack for players; the ball in a zoom window on its predicted path.

    The ball bypasses ByteTrack (it is tiny and low-confidence, ByteTrack would drop it);
    ``BallTracker`` follows it instead. Call ``hint_ball`` with the tracker's ``BallPath``
    (or None when the ball is lost) after every frame.
    """

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        tracker: str = "bytetrack.yaml",
        player_conf: float = 0.25,
        # In the 2x window the real ball scored 0.1-0.6 depending on where it sat in the window
        # (found in 25 of 30 test windows at 0.1, only 11 at 0.25), while nothing else in a
        # 320 px window reached 0.1.
        ball_conf: float = 0.1,
        people_imgsz: int = 640,  # whole frame, for the players
        zoom: float = 2.0,  # window enlargement; 3x enlarges the blur too and lets boots win
        window_frac: float = 0.25,  # window side as a share of the frame width (320 of 1280)
        tiles_per_frame: int = 4,  # zoomed pitch tiles searched per frame while the ball is lost
        grow_fracs: tuple[float, ...] = (0.375, 0.5),  # after 1, 2+ misses: 480, 640 px of 1280
        device: str | None = None,  # None/"auto": CUDA, then Apple mps, then CPU
        half: bool | None = None,  # FP16; None = on for CUDA only (on mps it shifts weak ball scores)
        warmup: bool = True,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("Detector needs ultralytics: pip install 'videoanalyser[football]'") from e
        self.model = YOLO(weights, task="detect")
        self.weights = weights
        self.player_conf, self.ball_conf = player_conf, ball_conf
        self.people_imgsz, self.zoom, self.window_frac = people_imgsz, zoom, window_frac
        self.tiles_per_frame = tiles_per_frame
        self.grow_fracs = tuple(grow_fracs)
        self._misses = 0  # frames in a row the ball was not seen in the window
        self.last_side = 0
        self._tile_cursor = 0
        self.device = resolve_device(device)
        self.half = (self.device not in ("cpu", "mps")) if half is None else bool(half)
        self._precision = _precision_kwargs(self.half)
        names = self.model.names
        self.class_map = {i: _NAME_MAP[n.lower()] for i, n in names.items() if n.lower() in _NAME_MAP}
        self.ball_classes = [i for i, v in self.class_map.items() if v == "ball"]
        if not self.ball_classes:
            raise ValueError(f"model {weights!r} has no ball class: {names}")
        self._tracker = self._make_tracker(tracker)
        self._path = None  # BallPath from the tracker, None = lost
        self.last_window: tuple[int, int, int, int] | None = None  # ball window of the last frame
        self.last_mode = "search"
        self.stats = {"zoom": 0, "search": 0}
        log.info("detector %s on %s: players at %d px, ball in a %gx zoom window", weights, self.device,
                 people_imgsz, zoom)
        if warmup:  # surface setup problems now, not on every frame
            self.model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, device=self.device, verbose=False)

    @staticmethod
    def _make_tracker(tracker: str):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        cfg = IterableSimpleNamespace(**YAML.load(check_yaml(tracker)))
        return BYTETracker(args=cfg)

    def describe(self) -> dict:
        """How players and the ball are found right now (performance panel)."""
        win = round(self.people_imgsz / self.zoom)
        return {"detector": f"YOLO {self.weights}",
                "device": self.device + (" (FP16)" if self.half else ""),
                "search": f"players: whole frame at {self.people_imgsz} px; ball: window on its path enlarged "
                          f"{self.zoom:g}x, {win} px, bigger after a miss; "
                          f"when lost, {self.tiles_per_frame} zoomed pitch tiles per frame",
                "ball_window_px": self.last_side if self.last_mode == "zoom" else None,
                "players": f"YOLO person boxes (conf >= {self.player_conf}) + ByteTrack ids",
                "ball_detect": f"YOLO sports ball (conf >= {self.ball_conf} in the zoomed window), not tracked by ByteTrack",
                "last_pass": self.last_mode}

    def hint_ball(self, path, seen: bool = True, t: float | None = None) -> None:
        """After each frame: the ball tracker's path (``BallPath``, None = lost) and whether the
        ball was seen in that frame. After a miss the next window grows a step (2x zoom kept)."""
        self._path = path
        self._misses = 0 if path is None or seen else self._misses + 1

    def window_side(self, w: int) -> int:
        """Window side for the next frame, in frame pixels: bigger after each missed frame."""
        frac = self.grow_fracs[min(self._misses, len(self.grow_fracs)) - 1] if self._misses else self.window_frac
        return max(8, round(w * frac))

    def prepare(self, frame: Frame) -> Prepared:
        """CPU part: pixels, window placement and enlarged crops. Can run while the model is busy
        with the previous frame (the window then comes from the path one frame older)."""
        bgr = np.ascontiguousarray(np.asarray(frame.image.convert("RGB"))[:, :, ::-1])
        h, w = bgr.shape[:2]
        path = self._path
        if path is None:  # lost: sweep the pitch with zoomed tiles
            side = max(8, round(w * self.window_frac))
            windows, mode = self._next_tiles(frame, w, h, side), "search"
        else:
            side = self.window_side(w)
            windows, mode = [zoom_window(path.at(frame.timestamp), w, h, side)], "zoom"
        crops = []
        for x0, y0, x1, y1 in windows:
            out = round((x1 - x0) * self.zoom)
            crops.append(cv2.resize(np.ascontiguousarray(bgr[y0:y1, x0:x1]), (out, out),
                                    interpolation=cv2.INTER_CUBIC))
        return Prepared(frame, bgr, windows, crops, mode)

    def detect(self, frame: Frame) -> list[Detection]:
        return self.detect_prepared(self.prepare(frame))

    def detect_prepared(self, p: Prepared) -> list[Detection]:
        """Model part: players on the whole frame, ball candidates in the windows, in frame pixels."""
        self.stats[p.mode] += 1
        self.last_mode = p.mode
        self.last_window = p.windows[0] if p.mode == "zoom" else None
        if p.mode == "zoom":
            self.last_side = p.windows[0][2] - p.windows[0][0]
        # Separate calls: batched with the square windows, the 1280x716 frame would be padded to a
        # square too (640x640 instead of 640x384, ~1.7x the work). Same-size windows share a call.
        people = self._predict([p.bgr], self.people_imgsz, 0.1, list(self.class_map))[0]  # 0.1: ByteTrack
        balls: dict[int, object] = {}
        for size in sorted({c.shape[0] for c in p.crops}):
            idx = [i for i, c in enumerate(p.crops) if c.shape[0] == size]
            res = self._predict([p.crops[i] for i in idx], size, self.ball_conf, self.ball_classes)
            balls.update(zip(idx, res))
        dets = [d for d in self._split(people, p.bgr, (0, 0), 1.0) if d.cls != "ball"]
        for i, (x0, y0, x1, y1) in enumerate(p.windows):
            dets += [d for d in self._split(balls[i], None, (x0, y0), (x1 - x0) / p.crops[i].shape[1])
                     if d.cls == "ball"]
        return dets

    def _next_tiles(self, frame: Frame, w: int, h: int, side: int) -> list[tuple[int, int, int, int]]:
        """The next few window-sized tiles of the pitch (tiles that are mostly crowd are skipped)."""
        from .ball import pitch_mask

        xs = np.linspace(0, max(w - side, 0), max(1, int(np.ceil(w / side)))).round().astype(int)
        ys = np.linspace(0, max(h - side, 0), max(1, int(np.ceil(h / side)))).round().astype(int)
        tiles = [(int(x), int(y), int(x) + min(side, w), int(y) + min(side, h)) for y in ys for x in xs]
        pitch = pitch_mask(frame.image)
        if pitch is not None:
            mask, scale = pitch
            def share(t):
                x0, y0, x1, y1 = (int(v * scale) for v in t)
                region = mask[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
                return float(region.mean()) if region.size else 0.0
            tiles = [t for t in tiles if share(t) >= 0.2] or tiles
        n = min(self.tiles_per_frame, len(tiles))
        start = self._tile_cursor % len(tiles)
        self._tile_cursor = start + n
        return [tiles[(start + i) % len(tiles)] for i in range(n)]

    def _predict(self, imgs: list[np.ndarray], imgsz: int, conf: float, classes: list[int]):
        return self.model.predict(imgs if len(imgs) > 1 else imgs[0], conf=conf, imgsz=imgsz, classes=classes,
                                  device=self.device, **self._precision, verbose=False)

    def _split(self, res, bgr: np.ndarray | None, offset: tuple[int, int], scale: float) -> list[Detection]:
        """Boxes of one prediction in frame coordinates (``* scale + offset``).

        Balls are passed through. People go through ByteTrack when ``bgr`` (the
        full frame) is given.
        """
        from ultralytics.engine.results import Boxes

        ox, oy = offset
        data = (res.boxes.data.cpu().numpy().astype(np.float32).copy()
                if res.boxes is not None else np.zeros((0, 6), np.float32))
        data[:, :4] *= scale
        data[:, [0, 2]] += ox
        data[:, [1, 3]] += oy
        kinds = [self.class_map.get(int(c)) for c in data[:, 5]]
        out: list[Detection] = []
        for row, k in zip(data, kinds):
            if k == "ball" and row[4] >= self.ball_conf:
                out.append(Detection("ball", tuple(float(v) for v in row[:4]), float(row[4]), None))
        if bgr is None:
            return out
        keep = [i for i, k in enumerate(kinds) if k not in (None, "ball") and data[i, 4] >= 0.1]
        people = Boxes(data[keep] if keep else np.zeros((0, 6), np.float32), bgr.shape[:2])
        for row in self._tracker.update(people, bgr):  # x1, y1, x2, y2, track_id, score, cls, idx
            x1, y1, x2, y2, tid, score, cls = row[:7]
            if score < self.player_conf * 0.5:
                continue
            box = (float(x1), float(y1), float(x2), float(y2))  # plain floats: numpy types break JSON
            out.append(Detection(self.class_map[int(cls)], box, float(score), int(tid)))
        return out
