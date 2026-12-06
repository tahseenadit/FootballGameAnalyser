"""Pluggable object detector + tracker.

``UltralyticsDetector`` runs a YOLO model with ByteTrack (``model.track``) so
players keep the same ``track_id`` across frames. Works with:

* COCO weights (e.g. ``yolo11m.pt``): ``person`` -> player, ``sports ball`` -> ball.
  Referees then come out as players and are filtered by the team classifier
  (their kit matches neither team).
* Football-specific weights with classes like player / goalkeeper / referee /
  ball, which are mapped by name automatically and are much better on the ball.

Implement ``Detector.detect`` to plug in anything else.
"""

from __future__ import annotations

import logging
import os
from typing import Protocol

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


RTDETR_BALL_CONF = 0.4


class UltralyticsDetector:
    """YOLO detection + ByteTrack for people; the ball bypasses the tracker.

    The ball is tiny in broadcast footage (often < 10 px) and usually detected
    with low confidence (0.1-0.5). ByteTrack only keeps confident, persistent
    boxes, so tracking everything would silently drop the ball. Players and
    referees therefore go through ByteTrack, while ball detections above
    ``ball_conf`` are passed straight to ``BallTracker``, which adds its own
    plausibility checks and temporal continuity.

    Search modes (``search``):

    * ``"window"`` (default): zoom on the ball. While the ball is being
      followed, players *and* ball are detected only in a ``focus_size``
      (640 px) window of the full-resolution frame centred on where the ball
      is expected (last position + its motion). One small pass per frame, with
      full detail on the ball and the players around it, which is all the
      pass / dribble / interception rules need. A full-frame search at
      ``imgsz`` runs when the ball is lost for ``reacquire_after`` frames and
      every ``full_every`` frames, so the window cannot lock onto a false ball.
    * ``"focus"``: players on the whole frame at ``people_imgsz`` (640) plus
      the ball in the window. Shows every player, costs two passes.
    * ``"full"``: whole frame at ``imgsz`` every frame (slowest).

    Call ``hint_ball`` with the confirmed ball position after each frame to
    steer the window; ``last_window`` is the region analysed in the last frame.
    """

    def __init__(
        self,
        weights: str = "yolo11m.pt",
        tracker: str = "bytetrack.yaml",
        player_conf: float = 0.25,
        ball_conf: float | None = None,  # None: 0.05 for YOLO, 0.4 for RT-DETR
        imgsz: int | None = None,  # None: 1280 for YOLO (the ball needs resolution), 640 for RT-DETR
        device: str | None = None,  # None/"auto": CUDA, then Apple mps, then CPU
        warmup: bool = True,
        search: str = "full",
        half: bool | None = None,  # FP16; None = on for CUDA, off on Apple mps and CPU
        people_imgsz: int = 640,
        focus_size: int = 640,
        reacquire_after: int = 3,
        full_every: int = 20,
    ) -> None:
        try:
            from ultralytics import RTDETR, YOLO
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("Detector needs ultralytics: pip install 'videoanalyser[football]'") from e
        if search not in ("window", "focus", "full"):
            raise ValueError(f"unknown search mode {search!r}")
        # RT-DETR (Baidu's real-time detection transformer) runs through the same ultralytics API:
        # rtdetr-l.pt / rtdetr-x.pt, or an exported .onnx of it. Everything after detection is unchanged.
        self.is_rtdetr = "rtdetr" in os.path.basename(str(weights)).lower()
        self.model = RTDETR(weights) if self.is_rtdetr else YOLO(weights, task="detect")
        # RT-DETR is sure about the real ball (~0.7) and unsure about ball-like things (<= 0.3), so it
        # needs a higher floor than YOLO, whose real ball can score under 0.2. It is trained at 640.
        if ball_conf is None:
            ball_conf = RTDETR_BALL_CONF if self.is_rtdetr else 0.05
        if imgsz is None:
            imgsz = 640 if self.is_rtdetr else 1280
        self.player_conf, self.ball_conf, self.imgsz = player_conf, ball_conf, imgsz
        self.search, self.people_imgsz, self.focus_size = search, people_imgsz, focus_size
        self.reacquire_after, self.full_every = reacquire_after, full_every
        self.device = resolve_device(device)
        # FP16 by default on NVIDIA. On Apple mps it is opt-in for YOLO (--fp16): faster, but it changes
        # the low-confidence ball detections the labels depend on. RT-DETR's ball scores are high, so
        # it is quantized to FP16 on mps by default (--fp32 turns it off).
        if half is None:
            half = self.device != "cpu" and (self.device != "mps" or self.is_rtdetr)
        self.half = bool(half)
        self._precision = _precision_kwargs(self.half)
        names = self.model.names
        self.class_map = {i: _NAME_MAP[n.lower()] for i, n in names.items() if n.lower() in _NAME_MAP}
        self.ball_classes = [i for i, v in self.class_map.items() if v == "ball"]
        if not self.ball_classes:
            raise ValueError(f"model {weights!r} has no ball class: {names}")
        self._tracker = self._make_tracker(tracker)
        self._hint: tuple[float, float] | None = None
        self._vel = (0.0, 0.0)
        self._lost = reacquire_after  # start with a full search
        self._since_full = 0
        self.last_window: tuple[int, int, int, int] | None = None  # region analysed in the last frame
        self.stats = {"window": 0, "focus": 0, "full": 0}
        log.info("detector %s on device %s, search=%s (window %d px, full search %d px)",
                 weights, self.device, search, focus_size, imgsz)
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
        mode = {"full": f"whole frame at {self.imgsz} px every frame",
                "window": f"{self.focus_size} px zoom window following the ball, full {self.imgsz} px search when lost",
                "focus": f"whole frame at {self.people_imgsz} px + {self.focus_size} px ball window"}[self.search]
        arch = "RT-DETR" if self.is_rtdetr else "YOLO"
        return {"detector": f"{arch} {getattr(self.model, 'ckpt_path', None) or ''}".strip(),
                "device": self.device + (" (FP16)" if self.half else ""),
                "search": mode,
                "players": f"{arch} person boxes (conf >= {self.player_conf}) + ByteTrack ids",
                "ball_detect": f"{arch} sports ball (conf >= {self.ball_conf}), not tracked by ByteTrack",
                "last_pass": "full" if self.last_window and self.last_window[:2] == (0, 0) else "window"}

    def hint_ball(self, xy: tuple[float, float] | None) -> None:
        """Confirmed ball position (frame pixels) after the last frame, or None if not seen."""
        if xy is None:
            self._lost += 1
            return
        if self._hint is not None and self._lost == 0:
            a = 0.5
            self._vel = (a * (xy[0] - self._hint[0]) + (1 - a) * self._vel[0],
                         a * (xy[1] - self._hint[1]) + (1 - a) * self._vel[1])
        else:
            self._vel = (0.0, 0.0)
        self._hint, self._lost = (float(xy[0]), float(xy[1])), 0

    def _predict(self, img: np.ndarray, imgsz: int, conf: float, classes: list[int]):
        return self.model.predict(img, conf=conf, imgsz=imgsz, classes=classes, device=self.device,
                                  **self._precision, verbose=False)[0]

    def _focus_window(self, w: int, h: int) -> tuple[int, int, int, int]:
        """Window centred where the ball should be next: last position plus its per-frame motion."""
        size = min(self.focus_size, w, h)
        cx = self._hint[0] + self._vel[0]
        cy = self._hint[1] + self._vel[1]
        x0 = int(min(max(cx - size / 2, 0), w - size))
        y0 = int(min(max(cy - size / 2, 0), h - size))
        return x0, y0, x0 + size, y0 + size

    def detect(self, frame: Frame) -> list[Detection]:
        bgr = np.ascontiguousarray(np.asarray(frame.image.convert("RGB"))[:, :, ::-1])
        h, w = bgr.shape[:2]
        low = min(self.ball_conf, 0.1)  # 0.1: ByteTrack's low-score association uses weak boxes too
        following = (self.search != "full" and self._hint is not None and self._lost < self.reacquire_after
                     and max(w, h) > self.focus_size)
        if self.search == "window" and following and self._since_full < self.full_every:
            return self._detect_window(bgr, w, h, low)
        if self.search == "focus" and following:
            return self._detect_focus(bgr, w, h, low)
        self.stats["full"] += 1
        self._since_full = 0
        self.last_window = (0, 0, w, h)
        res = self._predict(bgr, self.imgsz, low, list(self.class_map))
        return self._split(res, bgr, (0, 0))

    def _detect_window(self, bgr, w, h, low) -> list[Detection]:
        """Zoom: players and ball are both detected in a full-resolution window that follows the ball."""
        self.stats["window"] += 1
        self._since_full += 1
        x0, y0, x1, y1 = self.last_window = self._focus_window(w, h)
        res = self._predict(np.ascontiguousarray(bgr[y0:y1, x0:x1]), x1 - x0, low, list(self.class_map))
        return self._split(res, bgr, (x0, y0))

    def _detect_focus(self, bgr, w, h, low) -> list[Detection]:
        """Players on the whole frame at people_imgsz + ball in a full-resolution window."""
        self.stats["focus"] += 1
        x0, y0, x1, y1 = self.last_window = self._focus_window(w, h)
        window = np.ascontiguousarray(bgr[y0:y1, x0:x1])
        if self.device != "cpu" and x1 - x0 == self.people_imgsz:
            # GPU / Apple: one batched call for both images is cheaper than two calls.
            res, crop = self.model.predict([bgr, window], conf=low, imgsz=self.people_imgsz,
                                           classes=list(self.class_map), device=self.device,
                                           **self._precision, verbose=False)
        else:
            res = self._predict(bgr, self.people_imgsz, low, list(self.class_map))
            crop = self._predict(window, x1 - x0, self.ball_conf, self.ball_classes)
        out = self._split(res, bgr, (0, 0))
        return out + [d for d in self._split(crop, None, (x0, y0)) if d.cls == "ball"]

    def detect_batch(self, frames: list[Frame]) -> list[list[Detection]]:
        """Several frames in one GPU call (whole-frame search). A GPU finishes a batch of 2-4
        frames faster than the same frames one by one, so a bigger model can keep the frame rate.
        Tracking still runs frame by frame, in order."""
        if self.search != "full" or len(frames) == 1:
            return [self.detect(f) for f in frames]
        bgrs = [np.ascontiguousarray(np.asarray(f.image.convert("RGB"))[:, :, ::-1]) for f in frames]
        low = min(self.ball_conf, 0.1)
        results = self.model.predict(bgrs, conf=low, imgsz=self.imgsz, classes=list(self.class_map),
                                     device=self.device, **self._precision, verbose=False)
        self.stats["full"] += len(frames)
        h, w = bgrs[-1].shape[:2]
        self.last_window = (0, 0, w, h)
        return [self._split(res, bgr, (0, 0)) for res, bgr in zip(results, bgrs)]

    def _split(self, res, bgr: np.ndarray | None, offset: tuple[int, int]) -> list[Detection]:
        """Boxes of one prediction shifted by ``offset`` into frame coordinates.

        Balls are passed through. People go through ByteTrack when ``bgr`` (the
        full frame) is given, so track IDs stay consistent while the window moves.
        """
        from ultralytics.engine.results import Boxes

        ox, oy = offset
        data = (res.boxes.data.cpu().numpy().astype(np.float32).copy()
                if res.boxes is not None else np.zeros((0, 6), np.float32))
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


_RFDETR_SIZES = ("nano", "small", "medium", "base", "large")


class RFDETRDetector:
    """RF-DETR (Roboflow's real-time detection transformer) instead of YOLO.

    More accurate than YOLO on small objects such as a distant ball, at more cost
    per frame; the page's delayed view gives it that time. The whole frame is
    analysed every frame (no zoom window). Players are tracked with the same
    ByteTrack as the YOLO detector; balls bypass the tracker.

    COCO-pretrained weights find "person" and "sports ball". Fine-tuned football
    checkpoints (classes such as player, goalkeeper, referee, ball) also work:
    pass ``weights``. ``pip install 'videoanalyser[rfdetr]'``; the weights are
    downloaded from Roboflow on first use.
    """

    def __init__(
        self,
        size: str = "medium",
        weights: str | None = None,
        tracker: str = "bytetrack.yaml",
        player_conf: float = 0.25,
        ball_conf: float = 0.05,
        resolution: int | None = None,  # model input size; None = the model's default
        device: str | None = None,
        model=None,  # an already built model (tests)
    ) -> None:
        if size not in _RFDETR_SIZES:
            raise ValueError(f"unknown RF-DETR size {size!r}, use one of {_RFDETR_SIZES}")
        self.device = resolve_device(device)
        if model is None:
            try:
                import rfdetr
            except ImportError as e:  # pragma: no cover - optional dependency
                raise RuntimeError("RF-DETR needs: pip install 'videoanalyser[rfdetr]'") from e
            kwargs = {"device": "cuda" if self.device.isdigit() else self.device}
            if resolution:
                kwargs["resolution"] = resolution
            if weights:
                kwargs["pretrain_weights"] = weights
            model = getattr(rfdetr, f"RFDETR{size.capitalize()}")(**kwargs)
            if self.device not in ("cpu", "mps"):
                try:
                    model.optimize_for_inference()  # ~2x faster on NVIDIA GPUs
                except Exception as e:  # noqa: BLE001 - optional speed-up only
                    log.info("RF-DETR optimize_for_inference skipped: %r", e)
        self.model = model
        self.player_conf, self.ball_conf = player_conf, ball_conf
        self.class_map = self._class_map(model)
        if "ball" not in self.class_map.values():
            raise ValueError("RF-DETR model has no ball class")
        self._tracker = UltralyticsDetector._make_tracker(tracker)
        self.last_window: tuple[int, int, int, int] | None = None
        log.info("detector RF-DETR %s on device %s (whole frame every frame)", weights or size, self.device)

    @staticmethod
    def _class_map(model) -> dict[int, str]:
        """class id in predictions -> our class name."""
        names = list(getattr(model, "class_names", None) or [])
        try:
            from rfdetr.assets.coco_classes import COCO_CLASSES
        except ImportError:  # pragma: no cover
            COCO_CLASSES = {}
        coco = list(COCO_CLASSES.values())
        if not names or names == coco:  # COCO-pretrained: predictions carry COCO category ids (person=1, ball=37)
            table = COCO_CLASSES.items() if COCO_CLASSES else enumerate(names)
        else:  # fine-tuned checkpoint: 0-indexed class names
            table = enumerate(names)
        return {int(i): _NAME_MAP[n.lower()] for i, n in table if n.lower() in _NAME_MAP}

    def hint_ball(self, xy) -> None:  # the whole frame is searched every frame: nothing to steer
        pass

    def describe(self) -> dict:
        return {"detector": "RF-DETR", "device": self.device, "search": "whole frame every frame",
                "players": f"RF-DETR person boxes (conf >= {self.player_conf}) + ByteTrack ids",
                "ball_detect": f"RF-DETR sports ball (conf >= {self.ball_conf})", "last_pass": "full"}

    def detect(self, frame: Frame) -> list[Detection]:
        from ultralytics.engine.results import Boxes

        rgb = frame.image.convert("RGB")
        bgr = np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])
        h, w = bgr.shape[:2]
        self.last_window = (0, 0, w, h)
        low = min(self.ball_conf, 0.1)
        det = self.model.predict(rgb, threshold=low)
        xyxy = np.asarray(det.xyxy, np.float32).reshape(-1, 4)
        conf = np.asarray(det.confidence, np.float32).reshape(-1)
        cls = np.asarray(det.class_id).reshape(-1)
        out: list[Detection] = []
        people = []
        for box, c, k in zip(xyxy, conf, cls):
            kind = self.class_map.get(int(k))
            if kind == "ball" and c >= self.ball_conf:
                out.append(Detection("ball", tuple(float(v) for v in box), float(c), None))
            elif kind is not None and kind != "ball" and c >= 0.1:
                people.append([*box, c, int(k)])
        data = np.array(people, np.float32) if people else np.zeros((0, 6), np.float32)
        for row in self._tracker.update(Boxes(data, (h, w)), bgr):  # x1, y1, x2, y2, track_id, score, cls, idx
            x1, y1, x2, y2, tid, score, c = row[:7]
            if score < self.player_conf * 0.5:
                continue
            out.append(Detection(self.class_map[int(c)], (float(x1), float(y1), float(x2), float(y2)),
                                 float(score), int(tid)))
        return out


def make_detector(kind: str = "yolo", weights: str | None = None, *, imgsz: int | None = None,
                  ball_conf: float | None = None,
                  device: str | None = None, search: str = "full", rfdetr_size: str = "medium",
                  rfdetr_resolution: int | None = None, default_yolo: str = "yolo11n.pt", half: bool | None = None):
    """``kind`` "yolo" (UltralyticsDetector), "rtdetr" (UltralyticsDetector with rtdetr-l.pt) or "rfdetr"."""
    if kind == "rfdetr":
        return RFDETRDetector(rfdetr_size, weights, ball_conf=0.05 if ball_conf is None else ball_conf, device=device, resolution=rfdetr_resolution)
    if kind == "rtdetr":
        kind, default_yolo = "yolo", "rtdetr-l.pt"
    if kind == "yolo":
        return UltralyticsDetector(weights or default_yolo, imgsz=imgsz, ball_conf=ball_conf, device=device,
                                   search=search, half=half)
    raise ValueError(f"unknown detector {kind!r}")
