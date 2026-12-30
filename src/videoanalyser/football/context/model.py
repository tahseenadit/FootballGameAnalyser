"""Two kinds of attention on top of YOLO's players and ball.

YOLO turns a frame into boxes; the analyser turns boxes into players on the pitch (metres,
team, speed) and the ball. Every player, the ball and each team become a *token*, and:

1. **FrameAttention** (inside one frame): every token looks at every other token of the same
   frame. Who looks at whom is steered by where they stand: a small network turns the
   offset between two tokens into a bonus or penalty per attention head. Read out: who has the
   ball, where the ball is (also when YOLO did not see it), how long and wide each team is.
2. **TimeAttention** (across frames): the tokens of the frame being judged look at the same
   player's tokens and at the team tokens of other frames: some already processed, some later
   ones (from the queue). Read out: phase of play, formation, which team has the ball, and for
   every team-mate of the player on the ball the chance that a pass is completed / intercepted.

The pass chances only ever look at the past. With the later frames visible the model would
simply see how the pass ended, and "probability" would mean nothing; so TimeAttention runs
twice with the same weights, once with the later frames hidden (passes) and once with them
(phase, formation).

Nothing here needs to know where on the pitch the camera is looking: every frame is centred on
the players in view, as the app does not know the pitch lines.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

PHASES = ("build_up", "create", "finish", "transition", "quick_break", "direct", "set_play", "chaotic", "disruption")
FORMATIONS = ("442", "424", "541", "523", "4231", "532", "4141", "433", "451", "4321", "4132", "343")
PASS_OUTCOMES = ("completed", "intercepted", "other")  # other = out of play, offside, loose ball
# Seconds relative to the frame being judged. 0 is that frame.
PAST = (-20.0, -15.0, -10.0, -7.0, -5.0, -3.5, -2.5, -1.8, -1.2, -0.8, -0.4)
FUTURE = (0.4, 0.8, 1.2, 2.0, 3.0)
OFFSETS = (*PAST, 0.0, *FUTURE)
NOW = len(PAST)
SPAN_M = 20.0  # metres and m/s are divided by these before they enter the network
SPEED = 5.0


@dataclass
class ContextConfig:
    dim: int = 64
    heads: int = 4
    frame_layers: int = 2
    time_layers: int = 2
    dropout: float = 0.1


class BiasedAttention(nn.Module):
    """Multi-head attention + feed-forward, with an extra score per (query, key) pair and head."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.nq, self.nk, self.nf = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.kv, self.out = nn.Linear(dim, dim), nn.Linear(dim, 2 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mem, ok, bias=None):
        """x [B,Q,D], mem [B,K,D], ok [B,K] or [B,Q,K] (True = may be looked at), bias [B,H,Q,K]."""
        B, Q, D = x.shape
        q = self.q(self.nq(x)).view(B, Q, self.heads, -1).transpose(1, 2)
        k, v = self.kv(self.nk(mem)).view(B, mem.shape[1], 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        score = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
        if bias is not None:
            score = score + bias
        ok = ok[:, None, None] if ok.dim() == 2 else ok[:, None]
        w = score.masked_fill(~ok, -1e4).softmax(-1)
        y = (self.drop(w) @ v).transpose(1, 2).reshape(B, Q, D)
        x = x + self.drop(self.out(y))
        return x + self.drop(self.ff(self.nf(x))), w


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class FrameAttention(nn.Module):
    """Type 1. Tokens: [team 0, team 1, ball, player 1..N]."""

    PAIR = 8

    def __init__(self, c: ContextConfig) -> None:
        super().__init__()
        self.player = mlp(11, c.dim, c.dim)
        self.ball = mlp(5, c.dim, c.dim)
        self.team = nn.Parameter(torch.randn(c.dim) * 0.02)
        self.side = nn.Parameter(torch.randn(c.dim) * 0.02)  # + for team 0, - for team 1
        self.bias = nn.ModuleList(mlp(self.PAIR, 32, c.heads) for _ in range(c.frame_layers))
        self.layers = nn.ModuleList(BiasedAttention(c.dim, c.heads, c.dropout) for _ in range(c.frame_layers))
        self.norm = nn.LayerNorm(c.dim)
        self.holder = mlp(c.dim, c.dim, 1)
        self.nobody = mlp(c.dim, c.dim, 1)
        self.near_ball = mlp(c.dim, c.dim, 1)  # hidden ball: attention over the players ...
        self.ball_shift = mlp(c.dim, c.dim, 2)  # ... plus a shift
        self.shape = mlp(c.dim, c.dim, 2)

    def forward(self, xy, vel, vel_ok, ok, team, direction, ball, ball_vel, ball_ok, skill):
        """All per frame, F frames of N players: xy [F,N,2] metres, team [F,N] 0/1, direction [F,N] -1/0/1."""
        n = ok.sum(1).clamp(min=1)[:, None]
        centre = (xy * ok[..., None]).sum(1) / n
        p = (xy - centre[:, None]) * ok[..., None] / SPAN_M
        seen = ball_ok.float()[:, None]
        b = (ball - centre) * seen / SPAN_M
        side = 1.0 - 2.0 * team.float()  # team 0 = +1, team 1 = -1
        to_ball = (b[:, None] - p) * seen[:, None]
        v = vel * vel_ok[..., None] / SPEED
        feats = torch.cat([p, v, vel_ok[..., None].float(), direction[..., None].float(), to_ball,
                           to_ball.norm(dim=-1, keepdim=True), skill], -1)
        Fr, N = ok.shape
        players = self.player(feats) + side[..., None] * self.side
        balls = self.ball(torch.cat([b, ball_vel * seen / SPEED, seen], -1))
        teams = torch.stack([self.team + self.side, self.team - self.side]).expand(Fr, 2, -1)
        x = torch.cat([teams, balls[:, None], players], 1)
        # A team token sits at its players' centre, so distances mean something for it too.
        mine = torch.stack([(team == k) & ok for k in (0, 1)], 1).float()
        tc = mine @ p / mine.sum(-1, keepdim=True).clamp(min=1)
        pos = torch.cat([tc, b[:, None], p], 1)
        s = torch.cat([side.new_tensor([1.0, -1.0]).expand(Fr, 2), side.new_zeros(Fr, 1), side], 1)
        d = pos[:, None] - pos[:, :, None]
        dist = d.norm(dim=-1, keepdim=True)
        kind = torch.zeros(N + 3, device=xy.device)
        kind[:2], kind[2] = 1.0, -1.0
        pair = torch.cat([d, dist, torch.exp(-dist * SPAN_M / 3.0), (s[:, :, None] * s[:, None])[..., None],
                          s[:, :, None, None].abs().expand_as(dist),
                          kind[None, None, :, None].expand_as(dist), kind[None, :, None, None].expand_as(dist)], -1)
        may = torch.cat([ok.new_ones(Fr, 3), ok], 1)
        weights = []
        for layer, bias in zip(self.layers, self.bias):
            x, w = layer(x, x, may, bias(pair).permute(0, 3, 1, 2))
            weights.append(w)
        x = self.norm(x)
        tokens = x[:, 3:]
        hold = self.holder(tokens)[..., 0].masked_fill(~ok, -1e4)
        near = self.near_ball(tokens)[..., 0].masked_fill(~ok, -1e4).softmax(-1)
        return x, {
            "holder": torch.cat([hold, self.nobody(x[:, 2])], 1),  # last column = nobody
            "ball": centre + ((near[..., None] * p).sum(1) + self.ball_shift(x[:, 2])) * SPAN_M,
            "shape": F.softplus(self.shape(x[:, :2])) * SPAN_M,  # [F, team, (length, width)] metres
            "attention": weights[-1],
        }


class TimeAttention(nn.Module):
    """Type 2. The judged frame's tokens look at other frames, then at each other; twice."""

    def __init__(self, c: ContextConfig) -> None:
        super().__init__()
        self.when = mlp(4, c.dim, c.dim)
        self.over_time = nn.ModuleList(BiasedAttention(c.dim, c.heads, c.dropout) for _ in range(c.time_layers))
        self.within = nn.ModuleList(BiasedAttention(c.dim, c.heads, c.dropout) for _ in range(c.time_layers))
        self.norm = nn.LayerNorm(c.dim)

    def forward(self, x, ok, dt):
        """x [B,T,S,D] frame tokens (first 3 = teams, ball), ok [B,T,S], dt [B,T] seconds from the judged frame."""
        B, T, S, D = x.shape
        a = dt.abs()[..., None]
        x = x + self.when(torch.cat([dt[..., None] / 5, torch.log1p(a), torch.exp(-a), (dt > 0).float()[..., None]], -1))[:, :, None]
        now, now_ok = x[:, NOW], ok[:, NOW]
        # Keys for each slot: its own tokens in all frames, and both team tokens + ball of all frames.
        shared = x[:, :, :3].reshape(B, 1, T * 3, D).expand(B, S, T * 3, D)
        mem = torch.cat([x.transpose(1, 2), shared], 2).reshape(B * S, T * 4, D)
        mem_ok = torch.cat([ok.transpose(1, 2), ok[:, :, :3].reshape(B, 1, T * 3).expand(B, S, T * 3)], 2).reshape(B * S, T * 4)
        w = None
        for t_layer, s_layer in zip(self.over_time, self.within):
            y, w = t_layer(now.reshape(B * S, 1, D), mem, mem_ok)
            now, _ = s_layer(y.view(B, S, D), y.view(B, S, D), now_ok)
        # How much each frame was looked at (mean over heads, over the two team tokens).
        w = w.mean((1, 2)).view(B, S, 4 * T)
        w = w[..., :T] + w[..., T:].view(B, S, T, 3).sum(-1)
        return self.norm(now), w[:, :2].mean(1)


class FormationReader(nn.Module):
    """Formation of a team, from where its own players stand and nothing else, looked at over the window.

    Kept apart from the other tokens on purpose. Inside FrameAttention, where it could also see
    the ball, the opponents and the match so far, it learned the training matches by heart and was
    no better than always answering 4-4-2 on new ones.
    """

    LISTED = 11  # players per team

    def __init__(self, c: ContextConfig) -> None:
        super().__init__()
        self.read = nn.Sequential(nn.Linear(self.LISTED * 4 + 1, 2 * c.dim), nn.GELU(), nn.Dropout(c.dropout),
                                  nn.Linear(2 * c.dim, c.dim), nn.GELU(), nn.Dropout(c.dropout), nn.Linear(c.dim, c.dim))
        self.look = mlp(c.dim + 4, 32, 1)  # how much each frame counts
        self.out = nn.Sequential(nn.LayerNorm(c.dim), mlp(c.dim, c.dim, len(FORMATIONS)))

    def forward(self, xy, ok, team, direction, dt):
        """xy [B,T,N,2] metres, ok, team, direction [B,T,N], dt [B,T] -> logits [B,2,formations], frame weights [B,2,T]."""
        a = dt.abs()[..., None]
        when = torch.cat([dt[..., None] / 5, torch.log1p(a), torch.exp(-a), (dt > 0).float()[..., None]], -1)
        logits, weights = [], []
        for t in (0, 1):
            m = ((team == t) & ok).float()
            n = m.sum(-1, keepdim=True)
            own = (xy - ((xy * m[..., None]).sum(-2) / n.clamp(min=1))[..., None, :]) * m[..., None] / 10
            fwd = own[..., 0] * torch.where(direction == 0, 1.0, direction)
            hide = (1 - m) * 99
            i = (fwd + hide).argsort(-1)[..., :self.LISTED]  # from own goal forward
            there = m.gather(-1, i)
            wide = (own[..., 1] + hide).sort(-1).values[..., :self.LISTED] * there
            row = torch.stack([fwd.gather(-1, i) * there, own[..., 1].gather(-1, i) * there, there, wide], -1).flatten(-2)
            e = self.read(torch.cat([row, (direction * m).sum(-1, keepdim=True) / n.clamp(min=1)], -1))
            w = self.look(torch.cat([e, when], -1))[..., 0].masked_fill(n[..., 0] < 4, -1e4).softmax(-1)
            logits.append(self.out((w[..., None] * e).sum(-2)))
            weights.append(w)
        return torch.stack(logits, 1), torch.stack(weights, 1)


class PassLanes(nn.Module):
    """For each team-mate of the passer: look at every opponent, by where they stand on the way of the ball."""

    def __init__(self, c: ContextConfig) -> None:
        super().__init__()
        self.query = mlp(2 * c.dim + 5, c.dim, c.dim)
        self.key = mlp(c.dim + 7, c.dim, c.dim)
        self.lane = mlp(7, 32, 1)
        self.out = mlp(2 * c.dim, c.dim, len(PASS_OUTCOMES))
        self.choose = mlp(2 * c.dim, c.dim, 1)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, tokens, xy, vel, ok, team, passer):
        """tokens [B,N,D], passer [B] index -> outcome logits [B,N,3], target logits [B,N], opponent weights [B,N,N]."""
        B, N, D = tokens.shape
        i = torch.arange(B, device=xy.device)
        a, va = xy[i, passer], vel[i, passer]
        lane = xy - a[:, None]  # passer -> receiver
        L = lane.norm(dim=-1, keepdim=True).clamp(min=0.5)
        u = lane / L
        q = self.query(torch.cat([tokens, tokens[i, passer][:, None].expand(B, N, D), L / SPAN_M, (L / SPAN_M) ** 2,
                                  (vel * u).sum(-1, keepdim=True) / SPEED, (va[:, None] * u).sum(-1, keepdim=True) / SPEED,
                                  vel.norm(dim=-1, keepdim=True) / SPEED], -1))
        o = xy[:, None] - a[:, None, None]  # passer -> opponent, [B, receiver, opponent, 2]
        o = o.expand(B, N, N, 2)
        along = (o * u[:, :, None]).sum(-1, keepdim=True)
        across = (o[..., 0:1] * u[:, :, None, 1:2] - o[..., 1:2] * u[:, :, None, 0:1]).abs()
        off_lane = (o - u[:, :, None] * along.clamp(min=0).minimum(L[:, :, None])).norm(dim=-1, keepdim=True)
        to_recv = (o - lane[:, :, None]).norm(dim=-1, keepdim=True)
        to_pass = o.norm(dim=-1, keepdim=True)
        geo = torch.cat([along / L[:, :, None].clamp(min=2), across / 10, off_lane / 10, torch.exp(-off_lane / 2),
                         torch.exp(-to_recv / 3), torch.exp(-to_pass / 3),
                         (vel[:, None] * u[:, :, None]).sum(-1, keepdim=True) / SPEED], -1).clamp(-5, 5)
        k = self.key(torch.cat([tokens[:, None].expand(B, N, N, D), geo], -1))
        foe = ok & (team != team[i, passer][:, None])
        score = (q[:, :, None] * k).sum(-1) / D ** 0.5 + self.lane(geo)[..., 0]
        w = score.masked_fill(~foe[:, None], -1e4).softmax(-1) * foe[:, None]
        h = self.drop(torch.cat([q, (w[..., None] * k).sum(2)], -1))
        mate = ok & (team == team[i, passer][:, None])
        mate = mate & (torch.arange(N, device=xy.device)[None] != passer[:, None])
        return self.out(h), self.choose(h)[..., 0].masked_fill(~mate, -1e4), w, mate


class ContextModel(nn.Module):
    def __init__(self, cfg: ContextConfig | None = None) -> None:
        super().__init__()
        self.cfg = c = cfg or ContextConfig()
        self.frame = FrameAttention(c)
        self.time = TimeAttention(c)
        self.lanes = PassLanes(c)
        self.phase = mlp(2 * c.dim, c.dim, len(PHASES))
        self.formation = FormationReader(c)
        self.attacking = mlp(c.dim, c.dim, 1)

    def encode(self, b: dict) -> tuple[torch.Tensor, dict]:
        """Type 1 on every frame of the window: tokens [B,T,3+N,D] and its answers, [B*T, ...]."""
        B, T, N = b["ok"].shape
        flat = lambda k: b[k].reshape(B * T, *b[k].shape[2:])  # noqa: E731
        x, out = self.frame(*(flat(k) for k in ("xy", "vel", "vel_ok", "ok", "team", "direction", "ball", "ball_vel",
                                                "ball_ok", "skill")))
        return x.view(B, T, 3 + N, -1), out

    def judge(self, x: torch.Tensor, b: dict, passer: torch.Tensor | None = None) -> dict:
        """Type 2 for the frame at NOW. ``passer``: index of the player on the ball."""
        B, T, S, _ = x.shape
        ok = torch.cat([b["frame_ok"][..., None].expand(B, T, 3), b["ok"]], -1) & b["frame_ok"][..., None]
        full, seen = self.time(x, ok, b["dt"])
        out = {"frames_looked_at": seen,
               "formation": self.formation(b["xy"], b["ok"] & b["frame_ok"][..., None], b["team"], b["direction"], b["dt"])[0],
               "attacking": self.attacking(full[:, :2])[..., 0]}  # logits: which team has the ball
        # Phase is about the attack: read it from the attacking team's side first.
        p = out["attacking"].softmax(-1)[..., None, None]
        both = torch.stack([torch.cat([full[:, 0], full[:, 1]], -1), torch.cat([full[:, 1], full[:, 0]], -1)], 1)
        out["phase"] = (p[:, :, 0] * self.phase(both)).sum(1)
        if passer is not None:
            past = ok & (b["dt"] <= 0)[..., None]
            y, _ = self.time(x, past, b["dt"])
            o, c, w, mate = self.lanes(y[:, 3:], b["xy"][:, NOW], b["vel"][:, NOW] * b["vel_ok"][:, NOW, :, None],
                                       b["ok"][:, NOW], b["team"][:, NOW], passer)
            out.update(pass_outcome=o, pass_target=c, lane_opponents=w, mates=mate)
        return out

    def forward(self, b: dict, passer: torch.Tensor | None = None) -> tuple[dict, dict]:
        x, frame = self.encode(b)
        return frame, self.judge(x, b, passer)

    def save(self, path, **meta) -> None:
        torch.save({"config": asdict(self.cfg), "state": {k: v.half() for k, v in self.state_dict().items()},
                    "phases": PHASES, "formations": FORMATIONS, "meta": meta}, path)

    @classmethod
    def load(cls, path, device: str = "cpu") -> "ContextModel":
        d = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(d["phases"]) != PHASES or tuple(d["formations"]) != FORMATIONS:
            raise ValueError(f"{path} was trained with other phase / formation names")
        m = cls(ContextConfig(**d["config"]))
        m.load_state_dict({k: v.float() for k, v in d["state"].items()})
        m.meta = d["meta"]
        return m.to(device).eval()
