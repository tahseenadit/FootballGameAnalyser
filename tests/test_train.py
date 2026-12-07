import pytest
from PIL import Image

from videoanalyser.football.collect import Collector
from videoanalyser.football.types import Detection


def test_collector_saves_labelled_window(tmp_path):
    col = Collector(tmp_path, every_s=1.0, val_every=2)
    img = Image.new("RGB", (1280, 720), (40, 120, 40))
    window = (500, 200, 820, 520)
    dets = [Detection("ball", (650, 350, 660, 360), 0.6), Detection("player", (600, 300, 640, 400), 0.9),
            Detection("player", (100, 100, 140, 200), 0.9)]  # outside the window: left out
    assert col.maybe_add(img, 0.0, window, (655, 355), True, dets)
    assert not col.maybe_add(img, 0.5, window, (655, 355), True, dets)  # too soon
    assert not col.maybe_add(img, 2.0, window, (655, 355), False, dets)  # stand-in, not seen
    assert not col.maybe_add(img, 2.0, None, (655, 355), True, dets)  # searching, no window
    saved = list((tmp_path / "images" / "train").glob("*.jpg"))
    assert len(saved) == 1 and Image.open(saved[0]).size == (640, 640)
    label = tmp_path / "labels" / "train" / saved[0].with_suffix(".txt").name
    rows = [r.split() for r in label.read_text().splitlines() if r]
    assert sorted(r[0] for r in rows) == ["0", "1"]
    ball = next(r for r in rows if r[0] == "1")
    assert abs(float(ball[1]) - 155 / 320) < 1e-4 and abs(float(ball[3]) - 10 / 320) < 1e-4
    assert "1: ball" in (tmp_path / "data.yaml").read_text()
    assert col.maybe_add(img, 2.0, window, (655, 355), True, dets)
    assert len(list((tmp_path / "images" / "val").glob("*.jpg"))) == 1  # every 2nd goes to validation


def test_collector_skips_window_without_confident_ball(tmp_path):
    col = Collector(tmp_path)
    img = Image.new("RGB", (1280, 720))
    dets = [Detection("ball", (650, 350, 660, 360), 0.1)]
    assert not col.maybe_add(img, 0.0, (500, 200, 820, 520), (655, 355), True, dets)


def test_wide_config_has_256_fine_channels_and_two_classes():
    pytest.importorskip("ultralytics")
    from videoanalyser.football.train import P3_LAYER, wide_config

    cfg = wide_config()
    layer = cfg["head"][P3_LAYER - len(cfg["backbone"])]
    assert layer[2] == "C3k2" and layer[3][0] * cfg["scales"]["n"][1] == 256 and cfg["nc"] == 2
