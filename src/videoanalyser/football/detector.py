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

Both go to the model in one call. When the ball is lost (no path), the pitch is
searched with the same 2x zoom: it is cut into windows-sized tiles (only tiles that are
mostly pitch), and a few tiles are searched per frame alongside the players, so a
full sweep takes a few frames and each frame costs about as much as one 1280 px pass.
A whole-frame pass at 1280 px could not see the ball at all on a test frame.
"""

from __future__ import annotations

import logging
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


class ZoomDetector:
    """yolo11n + ByteTrack for players; the ball in a zoom window on its predicted path.

    The ball bypasses ByteTrack (it is tiny and low-confidence, ByteTrack would drop it);
    ``BallTracker`` follows it instead. Call ``hint_ball`` with the tracker's ``BallPath``
    (or None when the ball is lost) after every frame.
    """

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        ball_weights: str | None = None,  # model for the ball window only, e.g. yolo11s.pt; None = weights
        tracker: str = "bytetrack.yaml",
        player_conf: float = 0.25,
        ball_conf: float = 0.25,  # in the 2x window: real ball ~0.5, boots and socks mostly < 0.1
        people_imgsz: int = 640,  # whole frame, for the players
        zoom: float = 2.0,  # window enlargement; 3x enlarges the blur too and lets boots win
        window_frac: float = 0.25,  # window side as a share of the frame width (320 of 1280)
        tiles_per_frame: int = 4,  # zoomed pitch tiles searched per frame while the ball is lost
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
        # A wider model for the ball window: on 30 zoomed test windows yolo11s found the ball in 30
        # (median score 0.42), yolo11n in 25 (0.22). The players stay on the cheap model.
        same = not ball_weights or ball_weights == weights
        self.ball_model = self.model if same else YOLO(ball_weights, task="detect")
        self.ball_weights = weights if same else ball_weights
        self.player_conf, self.ball_conf = player_conf, ball_conf
        self.people_imgsz, self.zoom, self.window_frac = people_imgsz, zoom, window_frac
        self.tiles_per_frame = tiles_per_frame
        self._tile_cursor = 0
        self.device = resolve_device(device)
        self.half = (self.device not in ("cpu", "mps")) if half is None else bool(half)
        self._precision = _precision_kwargs(self.half)
        names = self.model.names
        self.class_map = {i: _NAME_MAP[n.lower()] for i, n in names.items() if n.lower() in _NAME_MAP}
        self.ball_classes = [i for i, v in self.class_map.items() if v == "ball"]
        if not self.ball_classes:
            raise ValueError(f"model {weights!r} has no ball class: {names}")
        bnames = self.ball_model.names
        self.ball_class_map = {i: _NAME_MAP[n.lower()] for i, n in bnames.items() if n.lower() in _NAME_MAP}
        self.ball_model_classes = [i for i, v in self.ball_class_map.items() if v == "ball"]
        if not self.ball_model_classes:
            raise ValueError(f"model {ball_weights!r} has no ball class: {bnames}")
        self._tracker = self._make_tracker(tracker)
        self._path = None  # BallPath from the tracker, None = lost
        self.last_window: tuple[int, int, int, int] | None = None  # ball window of the last frame
        self.last_mode = "search"
        self.stats = {"zoom": 0, "search": 0}
        log.info("detector %s on %s: players at %d px, ball in a %gx zoom window", weights, self.device,
                 people_imgsz, zoom)
        if warmup:  # surface setup problems now, not on every frame
            for m in {id(self.model): self.model, id(self.ball_model): self.ball_model}.values():
                m.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, device=self.device, verbose=False)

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
        return {"detector": f"YOLO {self.weights}" + (f", ball window: YOLO {self.ball_weights}"
                                                       if self.ball_model is not self.model else ""),
                "device": self.device + (" (FP16)" if self.half else ""),
                "search": f"players: whole frame at {self.people_imgsz} px; ball: {win} px window on its path, "
                          f"enlarged {self.zoom:g}x; when lost, {self.tiles_per_frame} zoomed pitch tiles per frame",
                "players": f"YOLO person boxes (conf >= {self.player_conf}) + ByteTrack ids",
                "ball_detect": f"YOLO sports ball (conf >= {self.ball_conf} in the zoomed window), not tracked by ByteTrack",
                "last_pass": self.last_mode}

    def hint_ball(self, path) -> None:
        """The ball tracker's path after the last frame (``BallPath``), or None when the ball is lost."""
        self._path = path

    def detect(self, frame: Frame) -> list[Detection]:
        bgr = np.ascontiguousarray(np.asarray(frame.image.convert("RGB"))[:, :, ::-1])
        h, w = bgr.shape[:2]
        side = max(8, round(w * self.window_frac))
        out = round(side * self.zoom)
        if self._path is None:  # lost: sweep the pitch with zoomed tiles
            self.stats["search"] += 1
            self.last_mode, self.last_window = "search", None
            windows = self._next_tiles(frame, w, h, side)
        else:
            self.stats["zoom"] += 1
            self.last_mode = "zoom"
            windows = [zoom_window(self._path.at(frame.timestamp), w, h, side)]
            self.last_window = windows[0]
        crops = [cv2.resize(np.ascontiguousarray(bgr[y0:y1, x0:x1]), (out, out), interpolation=cv2.INTER_CUBIC)
                 for x0, y0, x1, y1 in windows]
        low = 0.1  # ByteTrack's low-score association uses weak person boxes too
        if self.ball_model is self.model and out == self.people_imgsz:  # one call for frame and windows
            results = self._predict([bgr, *crops], self.people_imgsz, low, list(self.class_map))
            people, balls = results[0], results[1:]
        else:
            people = self._predict([bgr], self.people_imgsz, low, list(self.class_map))[0]
            balls = list(self._predict(crops, out, self.ball_conf, self.ball_model_classes, self.ball_model))
        dets = [d for d in self._split(people, bgr, (0, 0), 1.0) if d.cls != "ball"]
        cmap = self.class_map if self.ball_model is self.model else self.ball_class_map
        for res, (x0, y0, x1, y1) in zip(balls, windows):
            dets += [d for d in self._split(res, None, (x0, y0), (x1 - x0) / out, cmap) if d.cls == "ball"]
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

    def _predict(self, imgs: list[np.ndarray], imgsz: int, conf: float, classes: list[int], model=None):
        model = model or self.model
        return model.predict(imgs if len(imgs) > 1 else imgs[0], conf=conf, imgsz=imgsz, classes=classes,
                             device=self.device, **self._precision, verbose=False)

    def _split(self, res, bgr: np.ndarray | None, offset: tuple[int, int], scale: float,
               class_map: dict[int, str] | None = None) -> list[Detection]:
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
        kinds = [(class_map or self.class_map).get(int(c)) for c in data[:, 5]]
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
