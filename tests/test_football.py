import numpy as np
import pytest
from PIL import Image

from football_sim import SHIRTS, SimDetector, SimSource, frame_at
from videoanalyser.config import SamplerConfig
from videoanalyser.football import BallTracker, EventKind, FootballConfig, GroundMapper, PossessionDetector, TeamClassifier
from videoanalyser.football.analyzer import FootballAnalyzer, run_football
from videoanalyser.football.ball import BallState
from videoanalyser.football.config import EventThresholds
from videoanalyser.football.events import PlayerPos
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

TH = EventThresholds()


def ball(t, x, y=0.0, speed=0.0):
    return BallState(t, (x, y), (x, y), speed, True)


def run(det, script):
    out = []
    for t, players, b in script:
        out += det.update(t, players, b)
    return out


def hold(t0, t1, pid, team, x, step=0.1):
    t = t0
    while t < t1 - 1e-9:
        yield t, [PlayerPos(pid, team, (x, 0.0))], ball(t, x + 0.3)
        t = round(t + step, 6)


def test_brief_touch_by_opponent_is_not_interception():
    d = PossessionDetector(TH)
    script = list(hold(0, 1, 1, "A", 0))
    script += list(hold(1, 1.3, 5, "B", 0))  # 0.3 s < interception_min_s
    script += list(hold(1.3, 2.5, 1, "A", 0))
    assert run(d, script) == []


def test_slow_short_same_team_transfer_is_not_a_pass():
    d = PossessionDetector(TH)
    script = list(hold(0, 1, 1, "A", 0)) + list(hold(1, 2, 2, "A", 1.0))  # 1 m, no speed
    assert run(d, script) == []


def test_ball_loose_too_long_breaks_the_chain():
    d = PossessionDetector(TH)
    script = list(hold(0, 1, 1, "A", 0))
    script += [(1 + i * 0.1, [], ball(1 + i * 0.1, 20, speed=10)) for i in range(50)]  # 5 s loose
    script += list(hold(6, 7, 2, "A", 20))
    assert run(d, script) == []


def test_ball_tracker_bridges_gap_and_rejects_teleport():
    m = GroundMapper()
    m.px_per_m = 50.0
    bt = BallTracker(max_gap_s=0.5, confirm_frames=1)
    b = lambda x: [Detection("ball", (x - 5, 0, x + 5, 10), 0.5)]
    assert bt.update(0.0, b(100), m).observed
    s = bt.update(0.1, b(150), m)
    assert s.speed_mps == pytest.approx(5.0, rel=0.01)  # 50 px = 1 m in 0.1 s, smoothed 0.5 -> 5 m/s
    assert not bt.update(0.2, [], m).observed  # held through short gap
    assert bt.update(0.3, b(5000), m).observed is False  # 97 m jump in 0.2 s rejected
    assert bt.update(1.0, [], m) is None  # gap too long


def test_webvtt_and_json():
    from videoanalyser.football.events import Event

    e = Event(EventKind.PASS, 65.5, 65.0, 1, 2, "A", "A", 8.0, 12.0)
    vtt = to_webvtt([e], 2.5)
    assert vtt.startswith("WEBVTT") and "00:01:05.500 --> 00:01:08.000" in vtt and "Pass: Team A #1 -> #2" in vtt
    assert '"kind": "pass"' in to_json([e])


async def test_commentary_is_added_on_top_of_rules():
    from videoanalyser.backends.base import VLMBackend, VLMResult
    from videoanalyser.football.commentary import Commentator

    class Fake(VLMBackend):
        async def generate(self, frames, prompt, max_tokens):
            assert frames == [] and '"kind"' in prompt
            return VLMResult(text="What a move!")

    report = await run_football(SimSource(), SimDetector(), cfg(), commentator=Commentator(Fake()))
    assert len(report.commentary) == 3 and report.commentary[0][1] == "What a move!"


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
    r = analyzer.process(Frame(1, 0.1, img), dets + [fake])  # a new ball needs 2 frames to be accepted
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


def test_quick_rules_same_player_renumbered_is_not_a_pass():
    from videoanalyser.football.quick import QuickEventDetector

    d = QuickEventDetector()
    out = []
    for i in range(10):
        t = i * 0.1
        pid = 1 if i < 5 else 7  # tracker re-numbers the same player mid-way
        out += d.update(t, [PlayerPos(pid, "A", (0.0, 0.0))], ball(t, 0.3))
    assert out == [] and d.holder_id == 7


def test_quick_rules_single_frame_flicker_is_ignored():
    from videoanalyser.football.quick import QuickEventDetector

    d = QuickEventDetector()
    out = []
    for i in range(12):
        t = i * 0.1
        p = PlayerPos(5, "B", (0.0, 0.0)) if i == 6 else PlayerPos(1, "A", (0.0, 0.0))
        out += d.update(t, [p], ball(t, 0.3))
    assert out == []  # opponent "owned" the ball for one frame only


def test_ball_focus_window_follows_hint_and_falls_back_when_lost():
    from videoanalyser.football.detector import UltralyticsDetector

    d = UltralyticsDetector.__new__(UltralyticsDetector)  # no model needed for the window logic
    d.focus_size, d.reacquire_after = 640, 3
    d._hint, d._vel, d._lost = None, (0.0, 0.0), 3
    d.hint_ball((700.0, 250.0))
    assert d._focus_window(1280, 716) == (380, 0, 1020, 640)  # centred on x, clamped to the frame in y
    d.hint_ball((720.0, 250.0))  # moving right ~20 px/frame -> window leads the ball
    x0, _, x1, _ = d._focus_window(1280, 716)
    assert x0 + 320 > 720 and x1 - x0 == 640
    d.hint_ball((1270.0, 700.0))
    assert d._focus_window(1280, 716)[2:] == (1280, 716)  # never outside the frame
    for _ in range(3):
        d.hint_ball(None)
    assert d._lost >= d.reacquire_after  # next detect() does a full-frame search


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


def test_new_ball_can_require_two_consistent_frames():
    m = GroundMapper()
    m.px_per_m = 50.0
    bt = BallTracker(confirm_frames=2)
    b = lambda x: [Detection("ball", (x - 5, 0, x + 5, 10), 0.5)]
    assert bt.update(0.0, b(100), m) is None  # one-frame blip: not a ball yet
    assert bt.update(0.1, b(3000), m) is None  # somewhere else entirely: start over
    assert bt.update(0.2, b(3050), m).observed  # seen again close by: that's the ball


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
