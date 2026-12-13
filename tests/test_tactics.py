import math

from videoanalyser.football.tactics import (
    Perspective,
    TacticsAnalyzer,
    TacticsConfig,
    convex_hull,
    polygon_area,
    spanning_tree,
    split_lines,
    surrounded,
)
from videoanalyser.football.types import Detection

PX = 10.0  # px per metre in these tests


def to_ground(xy):
    return xy[0] / PX, xy[1] / PX


def player(tid, x_m, y_m):
    """Detection whose feet stand at (x_m, y_m) metres."""
    fx, fy = x_m * PX, y_m * PX
    return Detection("player", (fx - 10, fy - 50, fx + 10, fy), 0.9, tid)


# Team A defends the left goal (keeper at x=2), 4-4-2; team B stands to its right.
A = [(1, 2, 34)] + [(10 + i, 20, 10 + 16 * i) for i in range(4)] + [(20 + i, 35, 10 + 16 * i) for i in range(4)] \
    + [(30, 50, 25), (31, 50, 45)]
B = [(40 + i, 60 + 8 * (i % 3), 10 + 12 * i) for i in range(5)]


def frame(extra=()):
    return [(player(t, x, y), "A") for t, x, y in A] + [(player(t, x, y), "B") for t, x, y in B] + list(extra)


def test_geometry_helpers():
    hull = convex_hull([(0, 0), (2, 0), (2, 2), (0, 2), (1, 1)])
    assert len(hull) == 4 and polygon_area(hull) == 4
    assert split_lines([0, 1, 10, 11, 12, 30], gap_m=4, max_lines=4) == [[0, 1], [2, 3, 4], [5]]
    assert split_lines([0, 1, 2], gap_m=4, max_lines=4) == [[0, 1, 2]]
    ring = [(math.cos(a), math.sin(a)) for a in (0, 1.6, 3.2, 4.8)]
    assert surrounded((0, 0), ring, 150) and not surrounded((0, 0), [(1, 0), (1, 1), (1, -1)], 150)


def test_formation_back_line_and_direction():
    ta = TacticsAnalyzer()
    out = ta.update(0.0, frame(), to_ground, PX, None)
    a = out["teams"]["A"]
    assert ta.attack_dir("A") == 1 and ta.attack_dir("B") == -1
    assert a["formation"] == "4-4-2" and a["in_view"] == 10
    assert a["keeper"] == [20.0, 340.0]  # far behind the back four: not counted in the lines
    assert len(a["lines"][0]) == 4 and a["last_defender"][0] == 200.0
    assert a["length_m"] == 30.0 and a["width_m"] == 48.0 and a["style"] == "balanced"
    assert len(a["hull"]) >= 4
    assert "formation" not in out["teams"]["B"]  # only 5 in view


def test_duels_overload_even_and_box():
    cfg = TacticsConfig(label_confirm_frames=1)
    ta = TacticsAnalyzer(cfg)
    # nobody in close range (4 m): no duel at all
    assert ta.update(0.0, frame([(player(90, 56, 25), "B")]), to_ground, PX, 30)["duel"] is None
    # carrier A#30 at (50,25), team-mate A#31 is 20 m away: alone against B#90 at 3 m -> 1 v 1
    one = [(player(90, 53, 25), "B")]
    d = ta.update(0.0, frame(one), to_ground, PX, 30)["duel"]
    assert d["label"] == "1 v 1" and d["kind"] == "even"
    assert all(abs(math.dist(pt, (500, 250)) - 40) < 0.2 for pt in d["ring"])  # 4 m close range on the grass
    # a team-mate comes within 6 m -> 2 v 1 overload
    two = one + [(player(91, 48, 27), "A")]
    d = ta.update(0.1, frame(two), to_ground, PX, 30)["duel"]
    assert d["label"] == "2 v 1" and d["kind"] == "overload" and [m[0] for m in d["mates"]] == [91]
    # four opponents around him -> boxed in, with the box drawn through them in order
    box = [(player(90 + i, 50 + 3.5 * math.cos(a), 25 + 3.5 * math.sin(a)), "B") for i, a in enumerate((0, 1.6, 3.2, 4.8))]
    d = ta.update(0.2, frame(box), to_ground, PX, 30)["duel"]
    assert d["kind"] == "boxed" and d["label"] == "Boxed in by 4" and len(d["box"]) == 4 and d["pressure"] == 4


def test_pressing_opponent_and_label_needs_confirmation():
    ta = TacticsAnalyzer()  # label_confirm_frames = 2
    ta.update(0.0, frame([(player(90, 56, 25), "B")]), to_ground, PX, 30)
    d = ta.update(0.2, frame([(player(90, 54, 25), "B")]), to_ground, PX, 30)["duel"]
    assert d["pressing"] == 1 and d["opponents"][0][3] is True  # running at the carrier at 10 m/s
    # a different situation for one frame does not replace the shown label yet
    shown = d["label"]
    d = ta.update(0.3, frame([(player(90, 54, 25), "B"), (player(91, 48, 27), "A")]), to_ground, PX, 30)["duel"]
    assert d["raw_label"] == "2 v 1" and d["label"] == shown
    d = ta.update(0.4, frame([(player(90, 54, 25), "B"), (player(91, 48, 27), "A")]), to_ground, PX, 30)["duel"]
    assert d["label"] == "2 v 1"


def test_possession_share():
    ta = TacticsAnalyzer()
    for i in range(4):
        ta.update(i * 0.5, frame(), to_ground, PX, 30 if i < 3 else 40)
    out = ta.update(2.0, frame(), to_ground, PX, 40)
    assert out["possession"] == {"A": 0.5, "B": 0.5}  # 1 s each


def test_spanning_tree_links_nearest_team_mates():
    edges = spanning_tree([(0, 0), (10, 0), (1, 0), (11, 0)])
    assert sorted(tuple(sorted(e)) for e in edges) == [(0, 2), (1, 2), (1, 3)]


def test_perspective_from_player_heights():
    """Players get taller lower in the picture; depth comes out in metres, round trip is exact."""
    f_frac, W, H = 1.6, 1280, 720
    p = Perspective(f_frac)
    # players are 0.2 px tall per px down the picture (h = 0.2 * y)
    dets = [Detection("player", (x, y - 0.2 * y, x + 20, y), 0.9, i) for i, (x, y) in
            enumerate([(100, 200), (400, 300), (700, 420), (900, 560), (1100, 680), (300, 600)])]
    assert p.fit(dets, W, H) and abs(p.a - 0.2) < 1e-6 and abs(p.b) < 1e-6
    near, far = p.to_ground((640, 600)), p.to_ground((640, 300))
    assert far[1] > near[1]  # higher in the picture = further away
    assert abs(near[1] - f_frac * W * 1.8 / 120) < 1e-6  # depth = f * H / h
    for g in (near, far, p.to_ground((100, 450))):
        x, y = p.to_pixel(g)
        assert abs(p.to_ground((x, y))[0] - g[0]) < 1e-6 and abs(p.to_ground((x, y))[1] - g[1]) < 1e-6
    flat = Perspective()
    same = [Detection("player", (x, y - 50, x + 20, y), 0.9, i) for i, (x, y) in enumerate([(0, 100), (0, 300), (0, 500), (0, 600), (0, 700)])]
    assert not flat.fit(same, W, H)  # no height change with depth: falls back to the flat scale


def test_unteamed_player_pressed_against_the_carrier_is_an_opponent():
    ta = TacticsAnalyzer(TacticsConfig(label_confirm_frames=1))
    glued = player(90, 50.8, 25)  # boxes overlap the carrier's; no team yet (overlapping kits give no vote)
    d = ta.update(0.0, frame([(glued, None)]), to_ground, PX, 30)["duel"]
    assert d["label"] == "1 v 1" and d["opponents"][0][0] == 90
    apart = player(91, 53, 25)  # no team and not touching: left out (could be the referee)
    assert ta.update(0.1, frame([(apart, None)]), to_ground, PX, 30)["duel"] is None


def test_perspective_is_dropped_when_the_camera_zooms():
    p = Perspective()
    wide = [Detection("player", (x, y - 0.2 * y, x + 20, y), 0.9, i) for i, (x, y) in
            enumerate([(100, 200), (400, 300), (700, 420), (900, 560), (1100, 680)])]
    assert p.fit(wide, 1280, 720)
    close = [Detection("player", (x, y - 0.5 * y, x + 40, y), 0.9, i) for i, (x, y) in enumerate([(100, 400), (500, 420)])]
    assert not p.fit(close, 1280, 720)  # players 2.5x taller than the model says, too few to refit: flat scale


def test_flat_scale_still_shrinks_depth():
    """No perspective fit (all players the same height): 1 m in depth is still fewer pixels than across."""
    ta = TacticsAnalyzer(TacticsConfig(label_confirm_frames=1))
    beside = [(player(90, 53, 25), "B")]  # 3 m across: in the duel
    assert ta.update(0.0, frame(beside), to_ground, PX, 30, frame_size=(1280, 720))["duel"] is not None
    below = [(player(90, 50, 26.5), "B")]  # 15 px lower in the picture = 5 m in depth with ratio 0.3
    assert ta.update(0.1, frame(below), to_ground, PX, 30, frame_size=(1280, 720))["duel"] is None
