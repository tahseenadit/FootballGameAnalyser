import numpy as np
import pytest
from PIL import Image

from football_sim import SHIRTS, SimDetector, SimSource, frame_at
from videoanalyser.config import SamplerConfig
from videoanalyser.football import BallTracker, EventKind, FootballConfig, GroundMapper, TeamClassifier
from videoanalyser.football.analyzer import FootballAnalyzer, run_football
from videoanalyser.football.ball import BallState
from videoanalyser.football.overlay import VideoWriter, to_json, to_webvtt
from videoanalyser.football.teams import jersey_color
from videoanalyser.football.types import Detection
from videoanalyser.frames import Frame


def cfg(**kw):
    return FootballConfig(sampler=SamplerConfig(fps=10, width=1280), team_warmup_samples=40, **kw)


# ---------------------------------------------------------------- end to end


async def test_synthetic_match_detects_dribble_pass_interception(tmp_path):
    writer = VideoWriter(str(tmp_path / "out.mp4"), 10)
    report = await run_football(SimSource(), SimDetector(), cfg(), writer=writer)
    kinds = [(e.kind, e.from_id, e.to_id) for e in report.events]
    assert kinds == [
        (EventKind.DRIBBLE, 1, 1),
        (EventKind.PASS, 1, 2),
        (EventKind.INTERCEPTION, 2, 5),
    ]
    dribble, pas, inter = report.events
    assert 2.0 <= dribble.t <= 3.0 and dribble.distance_m >= 0.8  # quick rules: called within ~0.5 s
    assert 4.5 <= pas.t <= 5.0 and pas.peak_speed_mps > 8 and 7 <= pas.distance_m <= 9
    assert pas.from_team == pas.to_team and inter.from_team != inter.to_team
    assert report.frames_dropped == 0
    assert (tmp_path / "out.mp4").stat().st_size > 10_000


def test_team_classifier_separates_kits_and_flags_referee():
    tc = TeamClassifier(warmup=40)
    _, dets = frame_at(0.0)
    players = [d for d in dets if d.is_player]
    img = Image.fromarray(frame_at(0.0)[0])
    for _ in range(6):
        teams = tc.assign(img, players)
    by_id = {d.track_id: teams[i] for i, d in enumerate(players)}
    assert len({by_id[i] for i in (1, 2, 3, 4)}) == 1
    assert len({by_id[i] for i in (5, 6, 7, 8)}) == 1
    assert by_id[1] != by_id[5] and None not in (by_id[1], by_id[5])
    assert by_id[9] is None  # referee kit matches neither team


def test_jersey_color_ignores_grass():
    img = Image.new("RGB", (100, 100), (40, 140, 50))
    img.paste(SHIRTS["B"], (40, 20, 60, 50))
    c = jersey_color(img, Detection("player", (30, 10, 70, 100)))
    assert np.allclose(c, SHIRTS["B"], atol=5)


# ------------------------------------------------------------- rule details



def ball(t, x, y=0.0, speed=0.0):
    return BallState(t, (x, y), (x, y), speed, True)


def test_webvtt_and_json():
    from videoanalyser.football.events import Event

    e = Event(EventKind.PASS, 65.5, 65.0, 1, 2, "A", "A", 8.0, 12.0)
    vtt = to_webvtt([e], 2.5)
    assert vtt.startswith("WEBVTT") and "00:01:05.500 --> 00:01:08.000" in vtt and "Pass: Team A #1 -> #2" in vtt
    assert '"kind": "pass"' in to_json([e])


def test_homography_mapper():
    H = np.diag([0.1, 0.1, 1.0])  # 10 px = 1 m
    m = GroundMapper(H)
    assert m.ready and m.to_ground((50, 20)) == pytest.approx((5.0, 2.0))


def test_team_fit_without_referee_keeps_both_teams_whole():
    rng = np.random.default_rng(0)
    red = rng.normal((200, 30, 30), 8, (40, 3))
    blue = rng.normal((30, 60, 200), 8, (40, 3))
    tc = TeamClassifier()
    tc.fit(np.concatenate([red, blue]))
    assert tc.other_center is None
    assert {tc.predict_color(c) for c in red} == {"A"} and {tc.predict_color(c) for c in blue} == {"B"}


def test_resolve_device_falls_back_when_hardware_missing():
    from videoanalyser.football.detector import resolve_device

    none = {"cuda": False, "mps": False}
    mac = {"cuda": False, "mps": True}
    gpu = {"cuda": True, "mps": False}
    assert resolve_device(None, none) == "cpu"
    assert resolve_device("auto", mac) == "mps"
    assert resolve_device(None, gpu) == "0"
    assert resolve_device("0", none) == "cpu"  # the reported crash: device=0 without CUDA
    assert resolve_device("cuda:0", mac) == "mps"
    assert resolve_device("mps", none) == "cpu"
    assert resolve_device("0", gpu) == "0" and resolve_device("cpu", gpu) == "cpu"


def test_plausible_ball_rejects_off_pitch_and_wrong_size():
    from PIL import ImageDraw

    from videoanalyser.football.ball import plausible_ball

    img = Image.new("RGB", (400, 300), (40, 140, 50))  # grass
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, 400, 60), fill=(230, 230, 230))  # advertising board / stands
    ball = lambda x, y, r=4: Detection("ball", (x - r, y - r, x + r, y + r), 0.2)
    assert plausible_ball(img, ball(200, 200), player_height_px=60)  # on grass, 8 px vs 60 px player
    assert not plausible_ball(img, ball(200, 30), player_height_px=60)  # on the board
    assert not plausible_ball(img, ball(200, 200, r=15), player_height_px=60)  # 30 px: a head or shoe
    assert plausible_ball(img, ball(200, 200, r=15), player_height_px=None)  # no players yet: grass check only


def test_analyzer_ignores_implausible_balls():
    analyzer = FootballAnalyzer(cfg())
    arr, dets = frame_at(0.0)
    fake = Detection("ball", (600, 0, 610, 10), 0.9)  # high confidence, but in the top-left off the grass
    img = Image.fromarray(arr)
    from videoanalyser.football.analyzer import FootballAnalyzer as _A  # noqa: F401

    from PIL import ImageDraw
    ImageDraw.Draw(img).rectangle((560, 0, 650, 40), fill=(230, 230, 230))
    analyzer.process(Frame(0, 0.0, img), dets + [fake])
    r = analyzer.process(Frame(1, 0.1, img), dets + [fake])
    assert r.ball is not None and r.ball.pixel != fake.center


async def test_camera_following_the_ball_still_detects_events():
    """Broadcast cameras keep the ball near the centre; on screen the dribbler barely moves."""
    from football_sim import PanningDetector, PanningSource

    report = await run_football(PanningSource(), PanningDetector(), cfg())
    assert [(e.kind, e.from_id, e.to_id) for e in report.events] == [
        (EventKind.DRIBBLE, 1, 1),
        (EventKind.PASS, 1, 2),
        (EventKind.INTERCEPTION, 2, 5),
    ]

    # Without camera compensation the dribble is invisible.
    report = await run_football(PanningSource(), PanningDetector(), cfg(compensate_camera=False))
    assert EventKind.DRIBBLE not in [e.kind for e in report.events]


def test_camera_motion_measures_pan():
    from football_sim import frame_at_panning, pan_at

    from videoanalyser.football.camera import CameraMotion

    cam = CameraMotion()
    t0, t1 = 2.0, 3.0
    cam.update(Image.fromarray(frame_at_panning(t0)[0]))
    for i in range(1, 11):
        off = cam.update(Image.fromarray(frame_at_panning(t0 + i * 0.1)[0]))
    true_shift = -(pan_at(t1) - pan_at(t0))  # content moves left when the camera pans right
    assert abs(off[0] - true_shift) < 0.15 * abs(true_shift) + 4


def test_team_is_sure_only_after_agreeing_votes_and_overlapping_crops_do_not_vote():
    from videoanalyser.football.teams import TeamClassifier, _overlapped
    from videoanalyser.football.types import Detection

    tc = TeamClassifier()
    tc._votes[1].update({"A": 2})
    assert not tc.sure(1)
    tc._votes[1].update({"A": 1})
    assert tc.sure(1)
    tc._votes[1].update({"B": 2})
    assert not tc.sure(1)  # 3 A vs 2 B: not clear enough
    a = Detection("person", (100, 100, 140, 200), 0.9, 1)
    b = Detection("person", (110, 110, 150, 210), 0.9, 2)
    c = Detection("person", (400, 100, 440, 200), 0.9, 3)
    assert _overlapped(a, [a, b, c]) and not _overlapped(c, [a, b, c])


def test_ball_shaped_things_off_the_pitch_are_rejected():
    """A green banner in the stands passes the grass test, but it is not part of the pitch."""
    from videoanalyser.football.ball import pitch_mask, plausible_ball

    img = Image.new("RGB", (1280, 720), (60, 60, 70))  # stands
    from PIL import ImageDraw

    d = ImageDraw.Draw(img)
    d.rectangle((0, 300, 1280, 720), fill=(40, 140, 50))  # pitch
    d.rectangle((100, 60, 400, 160), fill=(40, 140, 50))  # green banner up in the crowd
    pitch = pitch_mask(img)
    in_crowd = Detection("ball", (240, 100, 252, 112), 0.9)
    on_grass = Detection("ball", (640, 500, 652, 512), 0.9)
    on_line = Detection("ball", (640, 301, 652, 313), 0.9)  # on the far touchline
    assert not plausible_ball(img, in_crowd, 100, pitch=pitch)
    assert plausible_ball(img, on_grass, 100, pitch=pitch) and plausible_ball(img, on_line, 100, pitch=pitch)


def test_teams_recover_when_first_frames_were_a_bad_sample():
    """Teams learned from the wrong scene (e.g. sharing started on a replay) are refitted from recent players."""
    from videoanalyser.football.teams import TeamClassifier
    from videoanalyser.football.types import Detection

    def frame_with(colors):
        img = Image.new("RGB", (100 * len(colors), 200), (40, 140, 50))
        from PIL import ImageDraw

        d = ImageDraw.Draw(img)
        dets = []
        for k, c in enumerate(colors):
            d.rectangle((k * 100 + 30, 40, k * 100 + 70, 190), fill=c)
            dets.append(Detection("player", (k * 100 + 30, 40, k * 100 + 70, 190), 0.9, 1000 + k))
        return img, dets

    tc = TeamClassifier(warmup=20)
    bad = [(250, 250, 0)] * 3 + [(120, 0, 160)] * 3 + [(0, 200, 220)] * 2  # a different scene's colours
    for _ in range(3):
        tc.assign(*frame_with(bad))
    assert tc.fitted
    match = [(200, 30, 30)] * 4 + [(150, 200, 240)] * 4  # the real kits: red and light blue
    out = {}
    for f in range(60):
        out = tc.assign(*frame_with(match))
    assert tc.refits >= 1
    refits = tc.refits
    for f in range(300):  # teams that work are left alone (refits move borderline players and delay labels)
        out = tc.assign(*frame_with(match))
    assert tc.refits == refits
    teams = [out[i] for i in range(8)]
    assert None not in teams and len(set(teams[:4])) == 1 and len(set(teams[4:])) == 1 and teams[0] != teams[4]


# ---------------------------------------------------------------- ball path


def _mapper():
    m = GroundMapper()
    m.px_per_m = 50.0
    return m


def _b(x, y=0.0, conf=0.5):
    return [Detection("ball", (x - 5, y - 5, x + 5, y + 5), conf)]


def test_unseen_ball_keeps_moving_along_its_path_then_is_lost():
    m, bt = _mapper(), BallTracker(max_gap_s=0.5, coast_s=0.5)
    bt.update(0.0, _b(100), m)
    s = bt.update(0.1, _b(150), m)  # 500 px/s, smoothed to 250 px/s
    assert s.observed and s.speed_mps == pytest.approx(5.0, rel=0.01)
    held = bt.update(0.2, [], m)
    assert not held.observed and 150 < held.pixel[0] < 180  # stand-in moved on, slowing
    later = bt.update(0.3, [], m)
    assert later.pixel[0] > held.pixel[0]
    assert bt.update(0.7, [], m) is None  # missing longer than max_gap_s
    assert bt.path is None


def test_far_ball_like_thing_cannot_take_over_but_one_on_the_path_can():
    m, bt = _mapper(), BallTracker(gate_m=2.0, gate_grow_mps=25.0)
    bt.update(0.0, _b(100), m)
    s = bt.update(0.05, _b(2000, conf=0.9) + _b(110, conf=0.1), m)  # 38 m away vs on the path
    assert s.observed and s.pixel == (110, 0)
    s = bt.update(0.10, _b(2000, conf=0.9), m)  # only the far one: not the ball
    assert not s.observed
    s = bt.update(0.6, _b(500), m)  # after 0.55 s missing the gate is 2 + 13.75 m = 790 px
    assert s.observed and s.pixel == (500, 0)


def test_lost_ball_restarts_from_the_most_confident_candidate():
    m, bt = _mapper(), BallTracker(max_gap_s=0.2)
    bt.update(0.0, _b(100), m)
    bt.update(0.1, [], m)
    s = bt.update(0.5, _b(900, conf=0.2) + _b(3000, conf=0.6), m)
    assert s.observed and s.pixel == (3000, 0)


def test_zoom_window_is_centred_on_the_path_and_stays_inside_the_frame():
    from videoanalyser.football.detector import zoom_window

    assert zoom_window((700, 250), 1280, 716, 320) == (540, 90, 860, 410)
    assert zoom_window((1270, 700), 1280, 716, 320) == (960, 396, 1280, 716)
    assert zoom_window((5, 5), 1280, 716, 320) == (0, 0, 320, 320)


def test_zoom_detector_maps_window_balls_back_to_the_frame(monkeypatch):
    """Players come from the whole frame, the ball from the enlarged window, in frame pixels.
    While the ball is lost, zoomed pitch tiles are searched a few at a time."""
    pytest.importorskip("ultralytics")
    import ultralytics

    from videoanalyser.football import detector as det_mod
    from videoanalyser.football.ball import BallPath

    class Res:
        def __init__(self, rows):
            import torch

            class B:
                data = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
            self.boxes = B()

    calls = []

    class FakeYOLO:
        names = {0: "person", 32: "sports ball"}

        def __init__(self, *a, **k):
            pass

        def predict(self, imgs, **k):
            calls.append((len(imgs), k["imgsz"]))
            assert all(i.shape[:2] == (640, 640) for i in imgs[1:])  # 320 px windows enlarged 2x
            # frame: one player and a weak "ball" (ignored); every window: a ball in its centre
            return [Res([[100, 100, 120, 160, 0.9, 0], [600, 300, 606, 306, 0.9, 32]])] + \
                [Res([[310, 310, 330, 330, 0.5, 32]]) for _ in imgs[1:]]

    class FakeTracker:
        def update(self, boxes, img):
            return [[*row[:4], 7, row[4], row[5], 0] for row in boxes.data.tolist()]

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setattr(det_mod.ZoomDetector, "_make_tracker", staticmethod(lambda t: FakeTracker()))
    d = det_mod.ZoomDetector(device="cpu", warmup=False, tiles_per_frame=4)
    frame = Frame(0, 1.0, Image.new("RGB", (1280, 716)))
    out = d.detect(frame)  # no path yet: the first 4 tiles
    assert calls[-1] == (5, 640) and d.last_mode == "search"
    assert [b.center for b in out if b.cls == "ball"] == [(160, 160), (480, 160), (800, 160), (1120, 160)]
    d.detect(frame)  # the sweep goes on with the next tiles
    assert calls[-1] == (5, 640)
    d.hint_ball(BallPath(1.0, (700.0, 250.0), (0.0, 0.0), 0.5))
    out = d.detect(frame)
    assert calls[-1] == (2, 640) and d.last_window == (540, 90, 860, 410) and d.last_mode == "zoom"
    balls = [o for o in out if o.cls == "ball"]
    assert [b.center for b in balls] == [pytest.approx((700, 250))]  # window centre, back in frame pixels
    assert [o.track_id for o in out if o.cls == "player"] == [7]


def test_ball_window_can_use_its_own_model(monkeypatch):
    """--ball-weights: players from the main model on the whole frame, the ball window from the other."""
    pytest.importorskip("ultralytics")
    import ultralytics

    from videoanalyser.football import detector as det_mod
    from videoanalyser.football.ball import BallPath

    class Res:
        def __init__(self, rows):
            import torch

            class B:
                data = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
            self.boxes = B()

    calls = []

    class FakeYOLO:
        names = {0: "person", 32: "sports ball"}

        def __init__(self, weights, task=None):
            self.weights = weights

        def predict(self, imgs, **k):
            imgs = imgs if isinstance(imgs, list) else [imgs]
            calls.append((self.weights, len(imgs), k["imgsz"]))
            if self.weights == "yolo11n.pt":
                return [Res([[100, 100, 120, 160, 0.9, 0], [600, 300, 606, 306, 0.9, 32]])]
            return [Res([[310, 310, 330, 330, 0.5, 32]]) for _ in imgs]

    class FakeTracker:
        def update(self, boxes, img):
            return [[*row[:4], 7, row[4], row[5], 0] for row in boxes.data.tolist()]

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    monkeypatch.setattr(det_mod.ZoomDetector, "_make_tracker", staticmethod(lambda t: FakeTracker()))
    d = det_mod.ZoomDetector("yolo11n.pt", ball_weights="yolo11s.pt", device="cpu", warmup=False)
    d.hint_ball(BallPath(1.0, (700.0, 250.0), (0.0, 0.0), 0.5))
    out = d.detect(Frame(0, 1.0, Image.new("RGB", (1280, 716))))
    assert calls == [("yolo11n.pt", 1, 640), ("yolo11s.pt", 1, 640)]
    assert [b.center for b in out if b.cls == "ball"] == [pytest.approx((700, 250))]  # only the window's ball
    assert [o.track_id for o in out if o.cls == "player"] == [7]
    assert "yolo11s.pt" in d.describe()["detector"]
