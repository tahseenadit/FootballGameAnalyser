import math

from videoanalyser.football.tactics import (
    TacticsAnalyzer,
    TacticsConfig,
    convex_hull,
    polygon_area,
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
    # carrier A#30 at (50,25), team-mate A#31 is 20 m away: alone against B#90 at 3 m -> 1 v 1
    one = [(player(90, 53, 25), "B")]
    d = ta.update(0.0, frame(one), to_ground, PX, 30)["duel"]
    assert d["label"] == "1 v 1" and d["kind"] == "even" and d["radius_px"] == 60.0
    # a team-mate comes within 6 m -> 2 v 1 overload
    two = one + [(player(91, 47, 28), "A")]
    d = ta.update(0.1, frame(two), to_ground, PX, 30)["duel"]
    assert d["label"] == "2 v 1" and d["kind"] == "overload" and [m[0] for m in d["mates"]] == [91]
    # four opponents around him -> boxed in, with the box drawn through them in order
    box = [(player(90 + i, 50 + 4 * math.cos(a), 25 + 4 * math.sin(a)), "B") for i, a in enumerate((0, 1.6, 3.2, 4.8))]
    d = ta.update(0.2, frame(box), to_ground, PX, 30)["duel"]
    assert d["kind"] == "boxed" and d["label"] == "Boxed in by 4" and len(d["box"]) == 4 and d["pressure"] == 4


def test_pressing_opponent_and_label_needs_confirmation():
    ta = TacticsAnalyzer()  # label_confirm_frames = 2
    ta.update(0.0, frame([(player(90, 56, 25), "B")]), to_ground, PX, 30)
    d = ta.update(0.2, frame([(player(90, 54, 25), "B")]), to_ground, PX, 30)["duel"]
    assert d["pressing"] == 1 and d["opponents"][0][3] is True  # running at the carrier at 10 m/s
    # a different situation for one frame does not replace the shown label yet
    shown = d["label"]
    d = ta.update(0.3, frame([(player(90, 54, 25), "B"), (player(91, 47, 28), "A")]), to_ground, PX, 30)["duel"]
    assert d["raw_label"] == "2 v 1" and d["label"] == shown
    d = ta.update(0.4, frame([(player(90, 54, 25), "B"), (player(91, 47, 28), "A")]), to_ground, PX, 30)["duel"]
    assert d["label"] == "2 v 1"


def test_possession_share():
    ta = TacticsAnalyzer()
    for i in range(4):
        ta.update(i * 0.5, frame(), to_ground, PX, 30 if i < 3 else 40)
    out = ta.update(2.0, frame(), to_ground, PX, 40)
    assert out["possession"] == {"A": 0.5, "B": 0.5}  # 1 s each
