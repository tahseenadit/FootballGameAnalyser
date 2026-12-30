"""Attention model: what may look at what, and the engine that feeds it from the analyser."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from football_sim import FPS, SimDetector, frame_at  # noqa: E402
from PIL import Image  # noqa: E402

from videoanalyser.football.analyzer import FootballAnalyzer  # noqa: E402
from videoanalyser.football.config import FootballConfig  # noqa: E402
from videoanalyser.football.context.data import SLOTS, camera_turn, skill_features  # noqa: E402
from videoanalyser.football.context.engine import WEIGHTS, ContextEngine, View, lookahead_for  # noqa: E402
from videoanalyser.football.context.model import FORMATIONS, NOW, OFFSETS, PHASES, ContextModel  # noqa: E402
from videoanalyser.frames import Frame  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return ContextModel().eval()


def batch(seed=0, B=2, players=14):
    g = np.random.default_rng(seed)
    T = len(OFFSETS)
    ok = np.zeros((B, T, SLOTS), bool)
    ok[:, :, :players] = True
    team = np.zeros((B, T, SLOTS), np.int64)
    team[:, :, 1:players:2] = 1
    f = lambda *s: g.normal(0, 1, s).astype(np.float32)  # noqa: E731
    b = {"xy": f(B, T, SLOTS, 2) * 12, "vel": f(B, T, SLOTS, 2) * 2, "vel_ok": ok.copy(), "ok": ok, "team": team,
         "direction": np.where(team == 0, 1, -1).astype(np.float32), "skill": f(B, T, SLOTS, 2) * 0.2,
         "ball": f(B, T, 2) * 10, "ball_vel": f(B, T, 2) * 5, "ball_ok": np.ones((B, T), bool),
         "dt": np.tile(np.array(OFFSETS, np.float32), (B, 1)), "frame_ok": np.ones((B, T), bool)}
    return {k: torch.as_tensor(v) for k, v in b.items()}


def test_pass_chances_never_see_later_frames_but_game_context_does(model):
    b, passer = batch(), torch.tensor([0, 1])
    c = {k: v.clone() for k, v in b.items()}
    for k in ("xy", "vel", "ball"):
        c[k][:, NOW + 1:] += 7.0 * torch.randn_like(c[k][:, NOW + 1:])
    with torch.no_grad():
        a, z = model(b, passer)[1], model(c, passer)[1]
    assert torch.equal(a["pass_outcome"], z["pass_outcome"]) and torch.equal(a["pass_target"], z["pass_target"])
    assert not torch.allclose(a["phase"], z["phase"]) and not torch.allclose(a["formation"], z["formation"])


def test_missing_frames_players_and_ball_are_ignored(model):
    b, passer = batch(), torch.tensor([0, 1])
    b["frame_ok"][:, 3], b["ok"][:, 3], b["ball_ok"][:, 5] = False, False, False
    c = {k: v.clone() for k, v in b.items()}
    c["xy"][:, 3] = 99.0
    c["xy"][:, :, 14:] = -50.0  # empty slots
    c["ball"][:, 5] = 77.0
    with torch.no_grad():
        (fa, a), (fz, z) = model(b, passer), model(c, passer)
    for k in ("phase", "formation", "pass_outcome", "attacking"):
        assert torch.allclose(a[k][:, :14] if k == "pass_outcome" else a[k], z[k][:, :14] if k == "pass_outcome" else z[k], atol=1e-5), k
    assert a["frames_looked_at"][:, 3].abs().max() < 1e-6
    assert (fa["holder"].softmax(-1)[:, 14:SLOTS] < 1e-6).all()


def test_where_the_camera_looks_and_player_order_do_not_matter(model):
    b, passer = batch(), torch.tensor([0, 1])
    c = {k: v.clone() for k, v in b.items()}
    c["xy"] += torch.tensor([30.0, -12.0])
    c["ball"] += torch.tensor([30.0, -12.0])
    order = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(1))
    for k in ("xy", "vel", "vel_ok", "ok", "team", "direction", "skill"):
        c[k] = c[k][:, :, order]
    where = torch.argsort(order)
    with torch.no_grad():
        (fa, a), (fz, z) = model(b, passer), model(c, where[passer])
    assert torch.allclose(a["phase"], z["phase"], atol=1e-3)
    assert torch.allclose(a["pass_outcome"][:, order][:, :, 0][c["ok"][:, NOW]], z["pass_outcome"][:, :, 0][c["ok"][:, NOW]], atol=1e-3)
    assert torch.allclose(fa["ball"] + torch.tensor([30.0, -12.0]), fz["ball"], atol=1e-3)


def test_view_round_trip_and_true_offsets():
    v = View(a=0.2, b=0.0, cx=640, focal=2048)
    for p in ((100, 300), (640, 500), (1200, 650)):
        assert v.pixel(*v.ground(*p)) == pytest.approx(p)
    assert v.ground(640, 300)[0] == v.ground(640, 600)[0] == 0  # straight ahead stays straight ahead at any depth
    f = View(0, 0, 640, 1, flat=50.0)
    assert f.pixel(*f.ground(200, 400)) == pytest.approx((200, 400))
    assert f.ground(0, 300)[1] > f.ground(0, 600)[1]  # higher in the picture = further away, as with perspective


def test_player_accuracy_starts_average_and_moves_with_passes():
    none, good, bad = (skill_features(np.float32(c), np.float32(n)) for c, n in ((0, 0), (20, 20), (5, 20)))
    assert abs(none[0]) < 1e-6 and none[1] == 0 and good[0] > 0 > bad[0]


def test_training_positions_are_turned_the_way_the_camera_sees_them():
    from types import SimpleNamespace

    line = np.array([[[40.0, y] for y in (-20, -5, 5, 20)]], np.float32)  # a back line, straight across the pitch
    turn = camera_turn(SimpleNamespace(xy=line), np.array([0]), np.ones((1, 4), bool), 0.0, 62.0)
    seen = (line @ turn)[0]
    assert np.allclose(np.linalg.norm(seen[0] - seen[3]), 40, atol=1e-3)  # distances stay
    assert np.ptp(seen[:, 0]) > 15  # but it looks slanted from the halfway line
    middle = camera_turn(SimpleNamespace(xy=line * [0, 1]), np.array([0]), np.ones((1, 4), bool), 0.0, 62.0)
    assert np.allclose(middle, np.eye(2), atol=1e-6)


def test_lookahead_fits_in_the_page_delay():
    assert [lookahead_for(d) for d in (0, 1, 3, 6, 30)] == [0, 0, 1, 3, 3]


@pytest.fixture(scope="module")
def played():
    """The simulated match, analysed; (results, analyzer) pairs replayed into engines below."""
    an, det, out = FootballAnalyzer(FootballConfig(team_warmup_samples=40)), SimDetector(), []
    for i in range(8 * FPS):
        frame = Frame(i, i / FPS, Image.fromarray(frame_at(i / FPS)[0]))
        out.append(an.process(frame, det.detect(frame)))
    return an, out


def replay(played, lookahead):
    an, results = played
    eng, answers = ContextEngine(lookahead_s=lookahead), []
    for r in results:
        eng.add(r, an)
        while (s := eng.due()) is not None:
            answers.append((r.frame.timestamp, eng.judge(s)))
    return eng, answers


@pytest.mark.skipif(not WEIGHTS.exists(), reason="no trained weights")
def test_engine_waits_for_queued_frames_and_answers_for_the_right_time(played):
    eng, answers = replay(played, 2.0)
    assert answers and all(now - a["t"] >= 2.0 - 1e-6 for now, a in answers)
    ts = [a["t"] for _, a in answers]
    assert ts == sorted(set(ts)) and min(np.diff(ts)) >= 0.19
    late = answers[-1][1]
    assert late["frames"]["queued"] == 4 and late["frames"]["past"] >= 6  # +0.4, 0.8, 1.2 and 2 s
    json.dumps(late)
    assert late["phase"]["attack"].replace(" ", "_") in PHASES
    assert all(f["name"].replace("-", "") in FORMATIONS for f in late["formation"].values())
    live = replay(played, 0.0)[1]
    assert all(now == a["t"] and a["frames"]["queued"] == 0 for now, a in live)
    rest = eng.due(flush=True)
    assert rest is not None and rest.t > late["t"]  # end of a file: judge without waiting


@pytest.mark.skipif(not WEIGHTS.exists(), reason="no trained weights")
def test_pass_options_are_team_mates_of_the_player_on_the_ball(played):
    _, answers = replay(played, 0.0)
    a = next(a for _, a in answers if abs(a["t"] - 3.4) < 0.11)
    assert a["passes"]["from"] == 1 and {o["to"] for o in a["passes"]["options"]} == {2, 3, 4}
    for o in a["passes"]["options"]:
        assert 0 <= o["completed"] + o["intercepted"] <= 1.001 and o["threat"] in (5, 6, 7, 8)
    assert sum(o["likely"] for o in a["passes"]["options"]) == pytest.approx(1, abs=0.01)


@pytest.mark.skipif(not WEIGHTS.exists(), reason="no trained weights")
def test_page_gets_context_messages_without_holding_up_the_boxes():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from test_live import message

    from videoanalyser.football.live import create_app

    app = create_app(SimDetector, FootballConfig(team_warmup_samples=40), metrics_interval_s=0,
                     context_factory=lambda s: ContextEngine(lookahead_s=s))
    context, results = [], []
    with TestClient(app).websocket_connect("/ws?delay=3") as ws:  # 1 s of queued frames
        for i in range(3 * FPS):
            ws.send_bytes(message(i / FPS))
            while True:
                r = ws.receive_json()
                (context if r["type"] == "context" else results).append(r)
                if r["type"] == "result":
                    break
        assert len(results) == 3 * FPS
        while not context:
            context.append(ws.receive_json())
    assert context[0]["type"] == "context" and context[0]["t"] <= results[-1]["t"] - 1.0 + 1e-6
