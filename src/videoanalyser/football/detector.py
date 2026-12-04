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
    """

    def __init__(
        self,
        weights: str = "yolo11m.pt",
        tracker: str = "bytetrack.yaml",
        player_conf: float = 0.25,
        ball_conf: float = 0.05,
        imgsz: int = 1280,  # the ball needs resolution: ~4 px at 640 is invisible
        device: str | None = None,  # None/"auto": CUDA, then Apple mps, then CPU
        warmup: bool = True,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("Detector needs ultralytics: pip install 'videoanalyser[football]'") from e
        self.model = YOLO(weights)
        self.player_conf, self.ball_conf, self.imgsz = player_conf, ball_conf, imgsz
        self.device = resolve_device(device)
        names = self.model.names
        self.class_map = {i: _NAME_MAP[n.lower()] for i, n in names.items() if n.lower() in _NAME_MAP}
        if not any(v == "ball" for v in self.class_map.values()):
            raise ValueError(f"model {weights!r} has no ball class: {names}")
        self._tracker = self._make_tracker(tracker)
        log.info("detector %s on device %s (imgsz %d)", weights, self.device, imgsz)
        if warmup:  # surface setup problems now, not on every frame
            self.model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, device=self.device, verbose=False)

    @staticmethod
    def _make_tracker(tracker: str):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        cfg = IterableSimpleNamespace(**YAML.load(check_yaml(tracker)))
        return BYTETracker(args=cfg)

    def detect(self, frame: Frame) -> list[Detection]:
        bgr = np.ascontiguousarray(np.asarray(frame.image.convert("RGB"))[:, :, ::-1])
        res = self.model.predict(
            bgr,
            conf=min(self.ball_conf, 0.1),  # 0.1: ByteTrack's low-score association uses weak boxes too
            imgsz=self.imgsz,
            classes=list(self.class_map),
            device=self.device,
            verbose=False,
        )[0]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            self._tracker.update(_empty_boxes(res), bgr)
            return []
        kinds = [self.class_map[c] for c in boxes.cls.int().tolist()]
        confs = boxes.conf.tolist()
        ball_idx = [i for i, k in enumerate(kinds) if k == "ball" and confs[i] >= self.ball_conf]
        people_idx = [i for i, k in enumerate(kinds) if k != "ball" and confs[i] >= 0.1]

        out: list[Detection] = []
        people = res[people_idx] if people_idx else None
        det = people.boxes.cpu().numpy() if people is not None else _empty_boxes(res)
        tracks = self._tracker.update(det, bgr)
        for row in tracks:  # x1, y1, x2, y2, track_id, score, cls, idx
            x1, y1, x2, y2, tid, score, cls = row[:7]
            if score < self.player_conf * 0.5:
                continue
            box = (float(x1), float(y1), float(x2), float(y2))  # plain floats: numpy types break JSON
            out.append(Detection(self.class_map[int(cls)], box, float(score), int(tid)))
        xyxy = boxes.xyxy.tolist()
        for i in ball_idx:
            out.append(Detection("ball", tuple(float(v) for v in xyxy[i]), float(confs[i]), None))
        return out


def _empty_boxes(res):
    return res[[]].boxes.cpu().numpy()
