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


class UltralyticsDetector:
    """YOLO detection + ByteTrack for people; the ball bypasses the tracker.

    The ball is tiny in broadcast footage (often < 10 px) and usually detected
    with low confidence (0.1-0.5). ByteTrack only keeps confident, persistent
    boxes, so tracking everything would silently drop the ball. Players and
    referees therefore go through ByteTrack, while ball detections above
    ``ball_conf`` are passed straight to ``BallTracker``, which adds its own
    plausibility checks and temporal continuity.

    Speed ("ball focus", on by default): one full-frame pass at 1280 px costs
    ~3x a 640 px pass. Players are big enough at 640 px; only the ball needs
    detail. So while the ball is being followed, each frame runs players on the
    whole frame at ``people_imgsz`` (640) plus a ``focus_size`` (640 px) window
    of the full-resolution frame around where the ball is expected. When the
    ball is lost for ``reacquire_after`` frames, it falls back to a full search
    at ``imgsz`` (1280) until the ball is found again. Call ``hint_ball`` with
    the confirmed ball position after each frame to steer the window.
    """

    def __init__(
        self,
        weights: str = "yolo11m.pt",
        tracker: str = "bytetrack.yaml",
        player_conf: float = 0.25,
        ball_conf: float = 0.05,
        imgsz: int = 1280,  # full search: the ball needs resolution, ~4 px at 640 is invisible
        device: str | None = None,  # None/"auto": CUDA, then Apple mps, then CPU
        warmup: bool = True,
        ball_focus: bool = True,
        people_imgsz: int = 640,
        focus_size: int = 640,
        reacquire_after: int = 3,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("Detector needs ultralytics: pip install 'videoanalyser[football]'") from e
        self.model = YOLO(weights)
        self.player_conf, self.ball_conf, self.imgsz = player_conf, ball_conf, imgsz
        self.ball_focus, self.people_imgsz, self.focus_size = ball_focus, people_imgsz, focus_size
        self.reacquire_after = reacquire_after
        self.device = resolve_device(device)
        self.half = self.device not in ("cpu", "mps")  # FP16 on NVIDIA GPUs: ~2x faster
        names = self.model.names
        self.class_map = {i: _NAME_MAP[n.lower()] for i, n in names.items() if n.lower() in _NAME_MAP}
        self.ball_classes = [i for i, v in self.class_map.items() if v == "ball"]
        if not self.ball_classes:
            raise ValueError(f"model {weights!r} has no ball class: {names}")
        self._tracker = self._make_tracker(tracker)
        self._hint: tuple[float, float] | None = None
        self._vel = (0.0, 0.0)
        self._lost = reacquire_after  # start with a full search
        self.stats = {"focus": 0, "full": 0}
        log.info("detector %s on device %s (full search %d px, ball focus %s)", weights, self.device, imgsz,
                 f"{people_imgsz}+{focus_size} px" if ball_focus else "off")
        if warmup:  # surface setup problems now, not on every frame
            self.model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, device=self.device, verbose=False)

    @staticmethod
    def _make_tracker(tracker: str):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        cfg = IterableSimpleNamespace(**YAML.load(check_yaml(tracker)))
        return BYTETracker(args=cfg)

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
                                  half=self.half, verbose=False)[0]

    def _focus_window(self, w: int, h: int) -> tuple[int, int, int, int]:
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
        focus = (self.ball_focus and self._hint is not None and self._lost < self.reacquire_after
                 and max(w, h) > self.people_imgsz)
        balls: list[Detection] = []
        if focus:
            self.stats["focus"] += 1
            x0, y0, x1, y1 = self._focus_window(w, h)
            window = np.ascontiguousarray(bgr[y0:y1, x0:x1])
            if self.device != "cpu" and x1 - x0 == self.people_imgsz:
                # GPU / Apple: one batched call for both images is cheaper than two calls.
                res, crop = self.model.predict([bgr, window], conf=low, imgsz=self.people_imgsz,
                                               classes=list(self.class_map), device=self.device,
                                               half=self.half, verbose=False)
            else:
                res = self._predict(bgr, self.people_imgsz, low, list(self.class_map))
                crop = self._predict(window, x1 - x0, self.ball_conf, self.ball_classes)
            if crop.boxes is not None:
                for (bx1, by1, bx2, by2), c, k in zip(crop.boxes.xyxy.tolist(), crop.boxes.conf.tolist(),
                                                      crop.boxes.cls.int().tolist()):
                    if self.class_map.get(k) == "ball" and c >= self.ball_conf:
                        balls.append(Detection("ball", (bx1 + x0, by1 + y0, bx2 + x0, by2 + y0), float(c), None))
        else:
            self.stats["full"] += 1
            res = self._predict(bgr, self.imgsz, low, list(self.class_map))
        out = self._people(res, bgr)
        boxes = res.boxes
        if boxes is not None and len(boxes):
            for xyxy, c, k in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist()):
                if self.class_map[k] == "ball" and c >= self.ball_conf:
                    balls.append(Detection("ball", tuple(float(v) for v in xyxy), float(c), None))
        return out + balls

    def _people(self, res, bgr: np.ndarray) -> list[Detection]:
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            self._tracker.update(_empty_boxes(res), bgr)
            return []
        kinds = [self.class_map[c] for c in boxes.cls.int().tolist()]
        confs = boxes.conf.tolist()
        idx = [i for i, k in enumerate(kinds) if k != "ball" and confs[i] >= 0.1]
        det = res[idx].boxes.cpu().numpy() if idx else _empty_boxes(res)
        out: list[Detection] = []
        for row in self._tracker.update(det, bgr):  # x1, y1, x2, y2, track_id, score, cls, idx
            x1, y1, x2, y2, tid, score, cls = row[:7]
            if score < self.player_conf * 0.5:
                continue
            box = (float(x1), float(y1), float(x2), float(y2))  # plain floats: numpy types break JSON
            out.append(Detection(self.class_map[int(cls)], box, float(score), int(tid)))
        return out


def _empty_boxes(res):
    return res[[]].boxes.cpu().numpy()
