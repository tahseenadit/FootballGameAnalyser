"""RT-DETR runs through UltralyticsDetector with its own defaults; no weights are downloaded."""

import pytest

pytest.importorskip("ultralytics")

import ultralytics

from videoanalyser.football import detector as det_mod


class _FakeModel:
    names = {0: "person", 32: "sports ball"}

    def __init__(self, weights, task=None):
        self.weights = weights

    def predict(self, *a, **k):
        return []


@pytest.fixture
def fake_models(monkeypatch):
    built = []

    class FakeRTDETR(_FakeModel):
        def __init__(self, weights):
            super().__init__(weights)
            built.append(("rtdetr", weights))

    class FakeYOLO(_FakeModel):
        def __init__(self, weights, task=None):
            super().__init__(weights)
            built.append(("yolo", weights))

    monkeypatch.setattr(ultralytics, "RTDETR", FakeRTDETR)
    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setattr(det_mod.UltralyticsDetector, "_make_tracker", lambda self, t: None)
    monkeypatch.setattr(det_mod, "resolve_device", lambda d: d or "cpu")  # pretend mps exists
    return built


def test_rtdetr_defaults(fake_models):
    d = det_mod.UltralyticsDetector("rtdetr-l.pt", device="mps", warmup=False)
    assert fake_models == [("rtdetr", "rtdetr-l.pt")]
    assert d.is_rtdetr and d.imgsz == 640 and d.ball_conf == det_mod.RTDETR_BALL_CONF
    assert d.half  # quantized to FP16 on Apple mps by default
    assert d.describe()["detector"].startswith("RT-DETR")


def test_rtdetr_fp32_and_overrides(fake_models):
    d = det_mod.UltralyticsDetector("rtdetr-l.pt", device="mps", half=False, ball_conf=0.3, imgsz=960,
                                    warmup=False)
    assert not d.half and d.ball_conf == 0.3 and d.imgsz == 960


def test_yolo_defaults_unchanged(fake_models):
    d = det_mod.UltralyticsDetector("yolo11n.pt", device="mps", warmup=False)
    assert fake_models == [("yolo", "yolo11n.pt")]
    assert not d.is_rtdetr and d.imgsz == 1280 and d.ball_conf == 0.05 and not d.half


def test_make_detector_rtdetr(fake_models):
    d = det_mod.make_detector("rtdetr", device="cpu")
    assert fake_models == [("rtdetr", "rtdetr-l.pt")]
    assert d.imgsz == 640 and not d.half  # no FP16 on CPU
