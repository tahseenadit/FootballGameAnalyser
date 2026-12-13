"""Team tactics from player positions: shape, lines (formation), back line, duels around the ball.

Everything is measured in pitch metres (camera pan removed, scaled by player height, see
geometry.py) and returned with pixel points of the current frame, so the page can draw it
on the video. All of it is about the players *in view*: a broadcast camera rarely shows a
whole team, so a formation of 7 visible players is a partial one and says so.

* Attack direction: per team, from which side of the other team it stands on average over
  ~10 s (a team's own goal is behind it). The camera is side-on, so "forward" is along the
  screen's x axis.
* Lines: outfield players sorted from own goal forward, split at gaps of ``line_gap_m`` or
  more (at most 4 lines): 4-4-2, 4-3-3, ... The first line is the back line; its deepest
  player is the last defender.
* Shape: convex hull of a team, its length (along the attack direction), width and area.
* Duel: only the players in close range of the ball carrier. The carrier + team-mates within
  ``duel_radius_m`` against the opponents within it: 1 v 1, 2 v 1 (overload), 1 v 2
  (outnumbered); no opponent that close = no duel. Four or more opponents within
  ``box_radius_m`` that surround the carrier (no gap wider than ``box_max_gap_deg``) make a
  box. Opponents running at the carrier faster than ``closing_mps`` are pressing.
* Structure: each team's players joined by a minimum spanning tree (every player to the
  team-mates closest on the pitch), the thin lines of broadcast analysis graphics.
* Runs: players faster than ``run_speed_mps``, with where they will be in ``run_ahead_s``.

Distances on the pitch: a broadcast camera looks down at the pitch at an angle, so a metre
across the pitch is far fewer pixels than a metre along it, and players far away are
smaller. ``Perspective`` fits how tall players are against how far down the picture their
feet are (h = a*y + b) and turns pixels into metres with a pinhole camera of focal length
``focal_frac`` frame widths: depth = f*H/h, side = (x - pan)*H/h. Without enough players at
different depths it falls back to the analyser's flat scale.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise

from .types import Detection

Point = tuple[float, float]


@dataclass
class TacticsConfig:
    line_gap_m: float = 4.0  # a gap this long between players (along the attack direction) starts a new line
    max_lines: int = 4
    formation_min_players: int = 7  # fewer outfield players in view: lines only, no formation name
    keeper_gap_m: float = 12.0  # deepest player this far behind the next one = goalkeeper, not in the lines
    compact_length_m: float = 30.0  # shorter (and narrower than compact_width_m) = compact
    compact_width_m: float = 40.0
    stretched_length_m: float = 45.0
    duel_radius_m: float = 4.0  # close range of the ball carrier: who is in the duel
    receive_ahead_s: float = 0.5  # ball in flight: the duel is around the player nearest where it will be this much later
    box_radius_m: float = 7.0  # opponents this close can box the carrier in
    box_min_players: int = 4
    box_max_gap_deg: float = 150.0  # they surround him when no angular gap between them is wider than this
    pressure_radius_m: float = 4.0
    closing_mps: float = 1.5  # running at the carrier at least this fast = pressing
    run_speed_mps: float = 4.0  # faster = a run, drawn as a dashed arrow
    run_ahead_s: float = 1.0  # the arrow ends where the run will be this much later
    focal_frac: float = 1.6  # camera focal length in frame widths (broadcast wide shot)
    player_height_m: float = 1.8
    perspective_min_players: int = 5
    perspective_smoothing: float = 0.2
    flat_depth_ratio: float = 0.3  # without a perspective fit: pixels per metre in depth / across (camera tilt)
    direction_tau_s: float = 10.0  # smoothing of each team's attack direction
    velocity_tau_s: float = 0.3
    label_confirm_frames: int = 2  # a new duel label must hold this many frames (no flicker)


def convex_hull(points: list[Point]) -> list[Point]:
    """Andrew's monotone chain; counter-clockwise, no repeated first point."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Point] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(poly: list[Point]) -> float:
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1]))) / 2


def split_lines(forward: list[float], gap_m: float, max_lines: int) -> list[list[int]]:
    """Indices grouped into lines, from own goal forward, split at the largest gaps >= gap_m."""
    order = sorted(range(len(forward)), key=lambda i: forward[i])
    if not order:
        return []
    gaps = [(forward[order[k + 1]] - forward[order[k]], k) for k in range(len(order) - 1)]
    cuts = sorted(k for g, k in sorted(gaps, reverse=True)[: max_lines - 1] if g >= gap_m)
    lines, start = [], 0
    for k in cuts:
        lines.append(order[start:k + 1])
        start = k + 1
    lines.append(order[start:])
    return lines


def surrounded(center: Point, others: list[Point], max_gap_deg: float) -> bool:
    """True when no angular gap between the others, seen from center, is wider than max_gap_deg."""
    if len(others) < 2:
        return False
    angles = sorted(math.degrees(math.atan2(p[1] - center[1], p[0] - center[0])) % 360 for p in others)
    gaps = [b - a for a, b in pairwise(angles)] + [angles[0] + 360 - angles[-1]]
    return max(gaps) <= max_gap_deg


def spanning_tree(points: list[Point]) -> list[tuple[int, int]]:
    """Edges (i, j) of the minimum spanning tree (Prim), shortest links first."""
    n = len(points)
    if n < 2:
        return []
    inside, edges = {0}, []
    best = {j: (math.dist(points[0], points[j]), 0) for j in range(1, n)}
    while best:
        j = min(best, key=lambda k: best[k][0])
        edges.append((best.pop(j)[1], j))
        inside.add(j)
        for k in best:
            d = math.dist(points[j], points[k])
            if d < best[k][0]:
                best[k] = (d, j)
    return edges


class Perspective:
    """Pixels <-> pitch metres for a tilted broadcast camera, from player heights (see module doc)."""

    def __init__(self, focal_frac: float = 1.6, player_height_m: float = 1.8, min_players: int = 5,
                 smoothing: float = 0.2) -> None:
        self.focal_frac, self.H, self.min_players, self.smoothing = focal_frac, player_height_m, min_players, smoothing
        self.a = self.b = None  # h = a*y + b (feet row y -> player height in px)
        self.f = 1.0
        self.pan = (0.0, 0.0)
        self._rows: tuple[float, float] | None = None
        self._heights: list[float] | None = None

    @property
    def ready(self) -> bool:
        return self.a is not None

    def fit(self, players: list[Detection], width: int, height: int) -> bool:
        """Update the height-vs-row line from this frame's players; False if it cannot be trusted."""
        self.f = self.focal_frac * width
        pts = [(d.foot[1], d.height) for d in players if d.height > 4]
        if self.ready and pts:  # the camera zoomed: players no longer match the model -> drop it
            ratio = sorted(h / self._h(y) for y, h in pts)[len(pts) // 2]
            if not 0.8 <= ratio <= 1.25:
                self.a = self.b = self._heights = None
        if len(pts) < self.min_players or max(y for y, _ in pts) - min(y for y, _ in pts) < 0.15 * height:
            return self.ready
        a = b = None
        for _ in range(2):  # least squares, then again without the worst outliers (crouching, cut-off boxes)
            n = len(pts)
            my, mh = sum(y for y, _ in pts) / n, sum(h for _, h in pts) / n
            vy = sum((y - my) ** 2 for y, _ in pts)
            if vy <= 0:
                return self.ready
            a = sum((y - my) * (h - mh) for y, h in pts) / vy
            b = mh - a * my
            keep = [(y, h) for y, h in pts if abs(h - (a * y + b)) <= 0.25 * max(1.0, a * y + b)]
            if len(keep) < self.min_players or len(keep) == len(pts):
                break
            pts = keep
        if a is None or a <= 0.01:  # players do not get taller lower in the picture: no usable perspective
            return self.ready
        rows = (0.3 * height, 0.8 * height)
        new = (a * rows[0] + b, a * rows[1] + b)
        if self._heights is None or not all(0.8 <= v / max(o, 1e-6) <= 1.25 for o, v in zip(self._heights, new)):
            self._heights = list(new)  # first fit, or the camera zoomed: start again rather than average
        else:  # smooth the heights at two fixed rows, not a and b (more stable)
            self._heights = [o + self.smoothing * (v - o) for o, v in zip(self._heights, new)]
        self._rows = rows
        (y1, y2), (h1, h2) = rows, self._heights
        if h2 <= h1:
            return self.ready
        self.a = (h2 - h1) / (y2 - y1)
        self.b = h1 - self.a * y1
        return True

    def _h(self, y: float) -> float:
        return max(2.0, self.a * y + self.b)

    def to_ground(self, xy: Point) -> Point:
        h = self._h(xy[1])
        return (xy[0] - self.pan[0]) * self.H / h, self.f * self.H / h

    def to_pixel(self, g: Point) -> Point:
        h = self.f * self.H / max(g[1], 1e-3)
        return g[0] * h / self.H + self.pan[0], (h - self.b) / self.a


@dataclass
class _Player:
    id: int
    team: str
    ground: Point  # metres
    pixel: Point  # feet, frame pixels
    keeper: bool = False


@dataclass
class TacticsAnalyzer:
    cfg: TacticsConfig = field(default_factory=TacticsConfig)

    def __post_init__(self) -> None:
        c = self.cfg
        self.perspective = Perspective(c.focal_frac, c.player_height_m, c.perspective_min_players,
                                       c.perspective_smoothing)
        self._to_pixel = lambda g: g
        self._side: dict[str, float] = {}  # team -> smoothed (own centroid x - other centroid x), metres
        self._prev: dict[int, tuple[float, Point]] = {}  # id -> (t, ground)
        self._vel: dict[int, Point] = {}
        self._possession: dict[str, float] = defaultdict(float)  # team -> seconds on the ball
        self._last_t: float | None = None
        self._label: tuple[str, str] | None = None  # shown duel (label, kind)
        self._pending: tuple[tuple[str, str] | None, int] = (None, 0)

    # -- helpers -------------------------------------------------------------------------------
    def attack_dir(self, team: str) -> int:
        """+1: the team attacks towards larger x; -1: towards smaller x; 0: not known yet."""
        side = self._side.get(team)
        if side is None or abs(side) < 1.0:
            return 0
        return -1 if side > 0 else 1  # standing on the right of the other team = own goal on the right

    def _update_motion(self, t: float, players: list[_Player]) -> None:
        dt = None if self._last_t is None else t - self._last_t
        for p in players:
            prev = self._prev.get(p.id)
            if prev is not None and 0 < t - prev[0] <= 1.0:
                pdt = t - prev[0]
                v = ((p.ground[0] - prev[1][0]) / pdt, (p.ground[1] - prev[1][1]) / pdt)
                a = min(1.0, pdt / self.cfg.velocity_tau_s)
                old = self._vel.get(p.id, v)
                self._vel[p.id] = (old[0] + a * (v[0] - old[0]), old[1] + a * (v[1] - old[1]))
            self._prev[p.id] = (t, p.ground)
        teams = sorted({p.team for p in players})
        if len(teams) == 2 and dt is not None and dt > 0:
            cx = {k: sum(p.ground[0] for p in players if p.team == k and not p.keeper)
                  / max(1, sum(1 for p in players if p.team == k and not p.keeper)) for k in teams}
            a = min(1.0, dt / self.cfg.direction_tau_s)
            for k, other in ((teams[0], teams[1]), (teams[1], teams[0])):
                d = cx[k] - cx[other]
                self._side[k] = d if k not in self._side else self._side[k] + a * (d - self._side[k])
        elif len(teams) == 2 and not self._side:  # first frame with both teams
            for k, other in ((teams[0], teams[1]), (teams[1], teams[0])):
                ck = [p.ground[0] for p in players if p.team == k]
                co = [p.ground[0] for p in players if p.team == other]
                self._side[k] = sum(ck) / len(ck) - sum(co) / len(co)

    def _team(self, team: str, players: list[_Player]) -> dict:
        c = self.cfg
        mine = [p for p in players if p.team == team]
        direction = self.attack_dir(team)
        fwd = (lambda p: direction * p.ground[0]) if direction else (lambda p: p.ground[0])
        # Goalkeeper: far behind everyone else (only judged with enough players and a known direction).
        ordered = sorted(mine, key=fwd)
        if direction and len(ordered) >= 3 and fwd(ordered[1]) - fwd(ordered[0]) >= c.keeper_gap_m:
            ordered[0].keeper = True
        outfield = [p for p in ordered if not p.keeper]
        out: dict = {"in_view": len(outfield), "attack_dir": direction}
        if len(outfield) >= 3:
            hull = convex_hull([p.ground for p in outfield])
            by_ground = {p.ground: p.pixel for p in outfield}
            out["hull"] = [[round(v, 1) for v in by_ground[g]] for g in hull]
            length = max(fwd(p) for p in outfield) - min(fwd(p) for p in outfield)
            width = max(p.ground[1] for p in outfield) - min(p.ground[1] for p in outfield)
            out.update(length_m=round(length, 1), width_m=round(width, 1), area_m2=round(polygon_area(hull), 0))
            out["style"] = ("compact" if length <= c.compact_length_m and width <= c.compact_width_m
                            else "stretched" if length >= c.stretched_length_m else "balanced")
            # The label sits above the team's most central player.
            cx = sum(p.ground[0] for p in outfield) / len(outfield)
            mid = min(outfield, key=lambda p: abs(p.ground[0] - cx))
            out["anchor"] = [round(v, 1) for v in mid.pixel]
        if len(outfield) >= 2:  # without a known direction the lines are drawn but not named or ordered
            groups = split_lines([fwd(p) for p in outfield], c.line_gap_m, c.max_lines)
            lines = [sorted((outfield[i] for i in g), key=lambda p: p.ground[1]) for g in groups]
            out["lines"] = [[[round(v, 1) for v in p.pixel] for p in line] for line in lines]
            out["line_ids"] = [[p.id for p in line] for line in lines]
            if direction and len(outfield) >= c.formation_min_players and len(lines) >= 2:
                out["formation"] = "-".join(str(len(line)) for line in lines)
            if direction:
                deepest = min(lines[0], key=fwd)
                out["last_defender"] = [round(v, 1) for v in deepest.pixel]
        if len(outfield) >= 2:
            edges = spanning_tree([p.ground for p in outfield])
            out["links"] = [[round(v, 1) for v in (*outfield[i].pixel, *outfield[j].pixel)] for i, j in edges]
        if any(p.keeper for p in mine):
            out["keeper"] = [round(v, 1) for v in next(p for p in mine if p.keeper).pixel]
        return out

    def _duel(self, carrier: _Player, players: list[_Player], glued: list[_Player] = ()) -> dict | None:
        """``glued``: players with no team yet whose box overlaps the carrier's (counted as opponents)."""
        c = self.cfg
        cg = carrier.ground

        def dist(p):
            return math.dist(p.ground, cg)

        mates = [p for p in players if p.team == carrier.team and p.id != carrier.id and dist(p) <= c.duel_radius_m]
        opps = [p for p in players if p.team != carrier.team and dist(p) <= c.box_radius_m] + list(glued)
        near_opps = [p for p in opps if dist(p) <= c.duel_radius_m]
        closing = []
        for p in opps:
            v = self._vel.get(p.id)
            d = dist(p)
            if v is not None and d > 0.1:
                toward = (v[0] * (cg[0] - p.ground[0]) + v[1] * (cg[1] - p.ground[1])) / d
                if toward >= c.closing_mps:
                    closing.append(p.id)
        boxed = len(opps) >= c.box_min_players and surrounded(cg, [p.ground for p in opps], c.box_max_gap_deg)
        att, dfn = 1 + len(mates), len(near_opps)
        if not boxed and dfn == 0:
            return None  # nobody in close range: no duel
        if boxed:
            label, kind = f"Boxed in by {len(opps)}", "boxed"
        else:
            label = f"{att} v {dfn}"
            kind = "overload" if att > dfn else "outnumbered" if dfn > att else "even"
        box = None
        if boxed:
            ring = sorted(opps, key=lambda p: math.atan2(p.ground[1] - cg[1], p.ground[0] - cg[0]))
            box = [[round(v, 1) for v in p.pixel] for p in ring]
        return {
            "carrier": carrier.id,
            "team": carrier.team,
            "at": [round(v, 1) for v in carrier.pixel],
            "ring": self._circle(cg, c.duel_radius_m),  # the close range, drawn on the grass
            "mates": [[p.id, round(p.pixel[0], 1), round(p.pixel[1], 1)] for p in mates],
            "opponents": [[p.id, round(p.pixel[0], 1), round(p.pixel[1], 1), p.id in closing] for p in near_opps],
            "box": box,
            "pressure": sum(1 for p in opps if dist(p) <= c.pressure_radius_m),
            "pressing": len(closing),
            "raw_label": label,
            "raw_kind": kind,
        }

    def _circle(self, center: Point, r: float, n: int = 32) -> list[list[float]]:
        pts = [self._to_pixel((center[0] + r * math.cos(2 * math.pi * k / n), center[1] + r * math.sin(2 * math.pi * k / n)))
               for k in range(n)]
        return [[round(x, 1), round(y, 1)] for x, y in pts]

    def _runs(self, players: list[_Player]) -> list[list]:
        c, out = self.cfg, []
        for p in players:
            v = self._vel.get(p.id)
            if v is None or math.hypot(*v) < c.run_speed_mps:
                continue
            end = self._to_pixel((p.ground[0] + v[0] * c.run_ahead_s, p.ground[1] + v[1] * c.run_ahead_s))
            out.append([p.id, p.team, round(p.pixel[0], 1), round(p.pixel[1], 1), round(end[0], 1), round(end[1], 1)])
        return out

    def _stable(self, label: tuple[str, str] | None) -> tuple[str, str] | None:
        """A new (label, kind) must repeat label_confirm_frames times before it replaces the shown one."""
        if label == self._label:
            self._pending = (None, 0)
            return self._label
        cand, n = self._pending
        n = n + 1 if cand == label else 1
        self._pending = (label, n)
        if n >= self.cfg.label_confirm_frames or self._label is None:
            self._label, self._pending = label, (None, 0)
        return self._label

    # -- main ------------------------------------------------------------------------------------
    def update(self, t: float, labelled: list[tuple[Detection, str | None]], to_ground, px_per_m: float | None,
               carrier_id: int | None, frame_size: tuple[int, int] | None = None,
               pan: tuple[float, float] = (0.0, 0.0)) -> dict:
        """One frame -> {"teams", "duel", "runs", "possession", "perspective"}.

        ``to_ground`` / ``px_per_m`` / ``pan`` are the analyser's flat mapping (fallback);
        with ``frame_size`` the camera perspective is fitted from the players' heights.
        """
        persp = self.perspective
        if frame_size is not None:
            persp.pan = pan
            persp.fit([d for d, _ in labelled if d.is_player], *frame_size)
        if frame_size is not None and persp.ready:
            ground, self._to_pixel = persp.to_ground, persp.to_pixel
        elif frame_size is not None:  # flat scale, but a metre in depth is still fewer pixels than across
            s, k = px_per_m or 1.0, self.cfg.flat_depth_ratio

            def ground(xy):
                return (xy[0] - pan[0]) / s, (xy[1] - pan[1]) / (s * k)

            self._to_pixel = lambda g: (g[0] * s + pan[0], g[1] * s * k + pan[1])
        else:
            s = px_per_m or 1.0
            ground = to_ground
            self._to_pixel = lambda g: (g[0] * s + pan[0], g[1] * s + pan[1])
        players = [
            _Player(d.track_id, team, ground(d.foot), d.foot)
            for d, team in labelled if team is not None and d.track_id is not None
        ]
        if self._last_t is not None and carrier_id is not None and t > self._last_t:
            team = next((p.team for p in players if p.id == carrier_id), None)
            if team is not None:
                self._possession[team] += min(t - self._last_t, 1.0)
        self._update_motion(t, players)
        self._last_t = t
        teams = {k: self._team(k, players) for k in sorted({p.team for p in players})}
        carrier = next((p for p in players if p.id == carrier_id), None)
        duel = None
        if carrier is not None:
            # A player pressed against the carrier often has no team yet: overlapping kits give no
            # colour vote, and the tracker tends to re-number players when they overlap. Someone that
            # close to the player on the ball is an opponent (team-mates keep their distance).
            cbox = next(d.bbox for d, _ in labelled if d.track_id == carrier_id)
            glued = [_Player(d.track_id, "?", ground(d.foot), d.foot) for d, team in labelled
                     if team is None and d.track_id is not None and d.track_id != carrier_id and d.is_player
                     and min(cbox[2], d.bbox[2]) > max(cbox[0], d.bbox[0])
                     and min(cbox[3], d.bbox[3]) > max(cbox[1], d.bbox[1])]
            duel = self._duel(carrier, players, glued)
        shown = self._stable((duel["raw_label"], duel["raw_kind"]) if duel else None)
        if duel is not None:
            duel["label"], duel["kind"] = shown if shown is not None else (duel["raw_label"], duel["raw_kind"])
        total = sum(self._possession.values())
        possession = {k: round(v / total, 3) for k, v in self._possession.items()} if total > 0 else {}
        return {"teams": teams, "duel": duel, "runs": self._runs(players), "possession": possession,
                "carrier": carrier_id if carrier is not None else None,
                "perspective": bool(frame_size is not None and persp.ready)}
