"""RF-DETR detector wiring, with a stand-in model (no weights are downloaded)."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("ultralytics")
from videoanalyser.football.detector import RFDETRDetector  # noqa: E402
from videoanalyser.frames import Frame  # noqa: E402


class FakeRFDETR:
    """Answers like rfdetr's predict(): supervision-style xyxy / confidence / class_id."""

    def __init__(self, class_names=None, rows=()):
        self.class_names = class_names
        self.rows = list(rows)
        self.thresholds = []

    def predict(self, image, threshold=0.5):
        self.thresholds.append(threshold)
        r = np.array([r for r in self.rows if r[4] >= threshold], np.float32).reshape(-1, 6)
        return SimpleNamespace(xyxy=r[:, :4], confidence=r[:, 4], class_id=r[:, 5].astype(int))


def frame(i):
    return Frame(i, i / 10, Image.new("RGB", (1280, 720), (40, 140, 50)))


def test_coco_pretrained_ids_map_to_players_and_ball_and_people_are_tracked():
    pytest.importorskip("rfdetr")
    rows = [(100, 200, 140, 300, 0.9, 1), (500, 200, 540, 300, 0.8, 1),  # COCO 1 = person
            (300, 290, 310, 300, 0.07, 37),  # COCO 37 = sports ball, low confidence is kept for the ball
            (900, 100, 950, 150, 0.9, 3)]  # a car: ignored
    det = RFDETRDetector(model=FakeRFDETR(rows=rows), device="cpu")
    out = []
    for i in range(3):
        out = det.detect(frame(i))
    balls = [d for d in out if d.cls == "ball"]
    players = [d for d in out if d.cls == "player"]
    assert len(balls) == 1 and balls[0].track_id is None and balls[0].conf == pytest.approx(0.07)
    assert len(players) == 2 and all(p.track_id is not None for p in players)
    assert det.model.thresholds[-1] == pytest.approx(0.05) and det.last_window == (0, 0, 1280, 720)


def test_fine_tuned_football_classes():
    rows = [(100, 200, 140, 300, 0.9, 1), (300, 290, 310, 300, 0.5, 0), (600, 200, 640, 300, 0.9, 3)]
    det = RFDETRDetector(model=FakeRFDETR(["ball", "player", "goalkeeper", "referee"], rows), device="cpu")
    for i in range(3):
        out = det.detect(frame(i))
    assert sorted(d.cls for d in out) == ["ball", "player", "referee"]


def test_model_without_ball_is_rejected():
    with pytest.raises(ValueError):
        RFDETRDetector(model=FakeRFDETR(["player", "referee"]), device="cpu")
