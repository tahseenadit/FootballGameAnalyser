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
    def __init__(
        self,
        weights: str = "yolo11m.pt",
        tracker: str = "bytetrack.yaml",
        conf: float = 0.15,  # low: the ball is small and often low-confidence
        imgsz: int = 1280,
        device: str | None = None,  # None/"auto": CUDA, then Apple mps, then CPU
        warmup: bool = True,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - optional dependency
            raise RuntimeError("Detector needs ultralytics: pip install 'videoanalyser[football]'") from e
        self.model = YOLO(weights)
        self.tracker, self.conf, self.imgsz = tracker, conf, imgsz
        self.device = resolve_device(device)
        names = self.model.names
        self.class_map = {i: _NAME_MAP[n.lower()] for i, n in names.items() if n.lower() in _NAME_MAP}
        if not any(v == "ball" for v in self.class_map.values()):
            raise ValueError(f"model {weights!r} has no ball class: {names}")
        log.info("detector %s on device %s", weights, self.device)
        if warmup:  # surface setup problems now, not on every frame
            self.model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, device=self.device, verbose=False)

    def detect(self, frame: Frame) -> list[Detection]:
        res = self.model.track(
            np.asarray(frame.image.convert("RGB"))[:, :, ::-1],  # ultralytics expects BGR arrays
            persist=True,
            tracker=self.tracker,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=list(self.class_map),
            device=self.device,
            verbose=False,
        )[0]
        out: list[Detection] = []
        boxes = res.boxes
        if boxes is None:
            return out
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        for xyxy, c, cls, tid in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist(), ids):
            out.append(Detection(self.class_map[cls], tuple(xyxy), float(c), tid))
        return out
