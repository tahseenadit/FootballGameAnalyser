"""videoanalyser-context-train: train the context model on SkillCorner open data and report how good it is.

    git clone https://github.com/SkillCorner/opendata        # with Git LFS, for the tracking files
    videoanalyser-context-train --data opendata/data/matches --work ~/context --epochs 12
    videoanalyser-live --context-weights ~/context/context.pt

Whole matches are held out: 4 for the reported numbers, 2 to pick the best epoch.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import SLOTS, Match, collate, prepare_match, sample
from .model import FORMATIONS, NOW, OFFSETS, PHASES, ContextConfig, ContextModel


def split(matches: list) -> tuple[list, list, list]:
    """Train, validation, test: by match, fixed by position in the sorted list."""
    test = matches[4::5]
    val = matches[2::10]
    return [m for m in matches if m not in test and m not in val], val, test


def losses(frame: dict, out: dict, b: dict) -> dict:
    B, T, N = b["ok"].shape
    ce = lambda logits, y: F.cross_entropy(logits, y, ignore_index=-100) if (y >= 0).any() else logits.sum() * 0  # noqa: E731
    hidden = (b["y_ball_ok"] & ~b["ball_ok"] & b["frame_ok"]).reshape(-1)
    shape_ok = (~torch.isnan(b["y_shape"]) & b["frame_ok"][..., None, None]).reshape(B * T, 2, 2)
    i = torch.arange(B)
    y_out = torch.where(b["y_target"] >= 0, b["y_outcome"], -100)
    return {
        "holder": ce(frame["holder"], b["y_holder"].reshape(-1)),
        "ball": (F.smooth_l1_loss(frame["ball"][hidden], b["y_ball"].reshape(-1, 2)[hidden], beta=2.0) / 10
                 if hidden.any() else frame["ball"].sum() * 0),
        "shape": F.l1_loss(frame["shape"][shape_ok], b["y_shape"].reshape(B * T, 2, 2)[shape_ok]) / 10,
        "attacking": 0.5 * ce(out["attacking"], b["y_attacking"]),
        "phase": ce(out["phase"], b["y_phase"]),
        "pass": 2 * ce(out["pass_outcome"][i, b["y_target"].clamp(min=0)], y_out),
        "target": 0.3 * ce(out["pass_target"], b["y_target"]),
    }


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Chance that a random positive scores higher than a random negative."""
    order = np.argsort(np.concatenate([score[y], score[~y]]), kind="stable")
    rank = np.empty(len(order))
    rank[order] = np.arange(1, len(order) + 1)
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((rank[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def binary(p: np.ndarray, y: np.ndarray) -> dict:
    q = p.clip(1e-4, 1 - 1e-4)
    return {"auc": round(auc(p, y), 3), "log_loss": round(float(-(y * np.log(q) + ~y * np.log(1 - q)).mean()), 4)}


@torch.no_grad()
def run(model, matches, kind: str, **kw) -> dict:
    """Model answers and labels on held-out anchors, as flat arrays."""
    model.eval()
    todo = [(m, *a) for m in matches for a in (m.pass_anchors() if kind == "pass" else m.context_anchors(40))]
    keep: dict[str, list] = {}
    only = kw.pop("frames", "all")
    for i in range(0, len(todo), 128):
        b = collate([sample(m, f, n, **kw) for m, f, n in todo[i:i + 128]])
        if only == "now":
            b["frame_ok"] &= b["dt"] == 0
            b["ok"] &= b["frame_ok"][..., None]
        fr, o = model(b, b["passer"] if kind == "pass" else None)
        B, T = b["dt"].shape
        k = torch.arange(B)
        row = {"holder": fr["holder"].view(B, T, -1)[:, NOW], "ball": fr["ball"].view(B, T, 2)[:, NOW],
               "shape": fr["shape"].view(B, T, 2, 2)[:, NOW], "xy": b["xy"][:, NOW], "ok": b["ok"][:, NOW],
               "vel": b["vel"][:, NOW], "team": b["team"][:, NOW], "dir": b["direction"][:, NOW],
               "ball_seen": b["ball_ok"][:, NOW], "y_ball": b["y_ball"][:, NOW], "y_ball_ok": b["y_ball_ok"][:, NOW],
               "y_holder": b["y_holder"][:, NOW], "y_shape": b["y_shape"][:, NOW], "phase": o["phase"],
               "formation": o["formation"], "attacking": o["attacking"], "looked": o["frames_looked_at"],
               **{x: b[x] for x in ("y_phase", "y_formation", "y_attacking", "passer", "y_target", "y_outcome", "xpass")}}
        if kind == "pass":
            row["outcome"] = o["pass_outcome"][k, b["y_target"]].softmax(-1)
            row["target"] = o["pass_target"]
        for a, v in row.items():
            keep.setdefault(a, []).append(v.numpy())
    return {a: np.concatenate(v) for a, v in keep.items()}


def lane_features(r: dict) -> np.ndarray:
    """Hand-made pass features for the baseline: length, nearest opponent to the receiver, to the lane, to the passer."""
    out = []
    for i in range(len(r["passer"])):
        p, t = r["xy"][i, r["passer"][i]], r["xy"][i, r["y_target"][i]]
        foes = r["xy"][i][r["ok"][i] & (r["team"][i] != r["team"][i, r["passer"][i]])]
        L = max(float(np.linalg.norm(t - p)), 0.5)
        if not len(foes):
            out.append([L, L * L / 30, 15, 15, 15])
            continue
        u = (t - p) / L
        s = ((foes - p) @ u).clip(0, L)
        out.append([L, L * L / 30, min(15, np.linalg.norm(foes - t, axis=1).min()),
                    min(15, np.linalg.norm(foes - p - s[:, None] * u, axis=1).min()),
                    min(15, np.linalg.norm(foes - p, axis=1).min())])
    return np.array(out, np.float32)


def logistic(x: np.ndarray, y: np.ndarray, xt: np.ndarray) -> np.ndarray:
    mu, sd = x.mean(0), x.std(0) + 1e-6
    f = lambda a: torch.tensor(np.c_[(a - mu) / sd, np.ones(len(a))], dtype=torch.float64)  # noqa: E731
    X, Y = f(x), torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100)

    def step():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ w, Y) + 1e-4 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(step)
    return torch.sigmoid(f(xt) @ w).detach().numpy()


def evaluate(model, train, test) -> dict:
    """Every number next to what a simple rule gets on the same frames."""
    from ..tactics import split_lines

    rep: dict = {"matches": [m.name for m in test]}
    full, hid = run(model, test, "context"), run(model, test, "context", hide_ball=True)
    # -- type 1: one frame
    y = full["y_holder"]
    has = (y >= 0) & (y < SLOTS)
    seen = has & full["ball_seen"]
    d = np.where(full["ok"], np.linalg.norm(full["xy"] - full["y_ball"][:, None], axis=-1), 1e9)
    players = lambda r: r["holder"][:, :SLOTS].argmax(1)  # noqa: E731
    centre = (full["xy"] * full["ok"][..., None]).sum(1) / full["ok"].sum(1)[:, None]
    to_c = np.where(full["ok"], np.linalg.norm(full["xy"] - centre[:, None], axis=-1), 1e9)
    rep["who_has_the_ball"] = {
        "frames": int(seen.sum()), "model": round(float((players(full) == y)[seen].mean()), 3),
        "rule_nearest_player": round(float((d.argmin(1) == y)[seen].mean()), 3),
        "ball_hidden_model": round(float((players(hid) == y)[seen].mean()), 3),
        "ball_hidden_rule_central_player": round(float((to_c.argmin(1) == y)[seen].mean()), 3)}
    k = hid["y_ball_ok"]
    err = lambda p: np.linalg.norm(p - hid["y_ball"], axis=-1)[k]  # noqa: E731
    rep["where_is_the_hidden_ball_m"] = {"frames": int(k.sum()), "model_median": round(float(np.median(err(hid["ball"]))), 2),
                                         "rule_centre_of_players_median": round(float(np.median(err(centre))), 2)}
    vis = np.full_like(full["y_shape"], np.nan)
    for i in range(len(y)):
        for t in (0, 1):
            pts = full["xy"][i][full["ok"][i] & (full["team"][i] == t)]
            if len(pts) >= 3:
                vis[i, t] = pts.max(0) - pts.min(0)
    ok = ~np.isnan(vis) & ~np.isnan(full["y_shape"])
    rep["team_length_width_m"] = {
        n: {"model_mae": round(float(np.abs(full["shape"] - full["y_shape"])[..., a][ok[..., a]].mean()), 2),
            "rule_players_in_view_mae": round(float(np.abs(vis - full["y_shape"])[..., a][ok[..., a]].mean()), 2)}
        for a, n in ((0, "length"), (1, "width"))}
    # -- type 2: several frames
    views = {"this_frame_only": run(model, test, "context", frames="now"),
             "plus_past": run(model, test, "context", future=False), "plus_past_and_queue": full}
    ph, fm = np.concatenate([m.phase[m.phase >= 0] for m in train]), np.concatenate([m.formation[m.formation >= 0] for m in train])
    y, major = full["y_phase"], np.bincount(ph).argmax()
    recall = lambda p: float(np.mean([(p == c)[y == c].mean() for c in np.unique(y)]))  # noqa: E731
    rep["phase"] = {"frames": len(y), "rule_most_common": round(float((y == major).mean()), 3),
                    **{n: {"accuracy": round(float((r["phase"].argmax(1) == y).mean()), 3),
                           "mean_recall": round(recall(r["phase"].argmax(1)), 3)} for n, r in views.items()}}
    ya = full["y_attacking"] >= 0
    rep["team_on_the_ball"] = {n: round(float((r["attacking"].argmax(1) == r["y_attacking"])[ya].mean()), 3) for n, r in views.items()}
    yf = full["y_formation"].reshape(-1)
    f = yf >= 0
    back = np.array([int(n[0]) for n in FORMATIONS])
    major = np.bincount(fm).argmax()
    rule = []
    for i, t in zip(*np.nonzero(full["y_formation"] >= 0)):
        mine = full["ok"][i] & (full["team"][i] == t)
        x = full["xy"][i][mine][:, 0] * full["dir"][i][mine]
        rule.append("".join(str(len(g)) for g in split_lines(list(x), 4.0, 4)))
    want = [FORMATIONS[c] for c in yf[f]]
    rep["formation"] = {"frames": int(f.sum()), "rule_most_common": round(float((yf[f] == major).mean()), 3),
                        "rule_split_lines": round(float(np.mean([a == b for a, b in zip(rule, want)])), 3),
                        **{n: round(float((r["formation"].reshape(-1, len(FORMATIONS)).argmax(1) == yf)[f].mean()), 3) for n, r in views.items()},
                        "back_line_size": {"rule_most_common": round(float((back[yf[f]] == back[major]).mean()), 3),
                                           **{n: round(float((back[r["formation"].reshape(-1, len(FORMATIONS)).argmax(1)] [f] == back[yf[f]]).mean()), 3)
                                              for n, r in views.items()}}}
    # -- passes: only the past is visible
    r, tr = run(model, test, "pass"), run(model, train, "pass")
    noskill = run(model, test, "pass", skill=False)
    hist = {n: v for n, v in run(model, test, "pass", frames="now").items()}
    x, xt = lane_features(tr), lane_features(r)
    rep["passes"] = {"count": len(r["y_outcome"])}
    for name, c in (("completed", 0), ("intercepted", 1)):
        yy, yt = r["y_outcome"] == c, tr["y_outcome"] == c
        rep["passes"][name] = {
            "share": round(float(yy.mean()), 3), "model": binary(r["outcome"][:, c], yy),
            "model_without_player_accuracy": binary(noskill["outcome"][:, c], yy),
            "model_this_frame_only": binary(hist["outcome"][:, c], yy),
            "baseline_average": {"auc": 0.5, "log_loss": binary(np.full(len(yy), yt.mean()), yy)["log_loss"]},
            "baseline_logistic_distances": binary(logistic(x, yt.astype(float), xt), yy)}
    has = ~np.isnan(r["xpass"])
    yy = r["y_outcome"][has] == 0
    rep["passes"]["completed_where_skillcorner_has_a_value"] = {
        "count": int(has.sum()), "model": binary(r["outcome"][has, 0], yy), "skillcorner_xpass": binary(r["xpass"][has], yy)}
    bins = np.quantile(r["outcome"][:, 0], [0, 0.1, 0.25, 0.5, 0.75, 1])
    which = np.digitize(r["outcome"][:, 0], bins[1:-1])
    rep["passes"]["calibration_completed"] = [
        {"said": round(float(r["outcome"][which == q, 0].mean()), 3), "happened": round(float((r["y_outcome"][which == q] == 0).mean()), 3),
         "n": int((which == q).sum())} for q in range(5)]
    mate = r["ok"] & (r["team"] == r["team"][np.arange(len(r["passer"])), r["passer"]][:, None])
    mate[np.arange(len(mate)), r["passer"]] = False
    dm = np.where(mate, np.linalg.norm(r["xy"] - r["xy"][np.arange(len(mate)), r["passer"]][:, None], axis=-1), 1e9)
    rep["who_gets_the_pass"] = {"model": round(float((r["target"].argmax(1) == r["y_target"]).mean()), 3),
                                "rule_nearest_team_mate": round(float((dm.argmin(1) == r["y_target"]).mean()), 3)}
    rep["frames_looked_at"] = {f"{o:+g}s": round(float(v), 3) for o, v in zip(OFFSETS, full["looked"].mean(0))}
    return rep


def fit_formation(model: ContextModel, train, val, steps: int, seed: int = 0, batch: int = 192, lr: float = 2e-3, log=print) -> None:
    """The formation reader shares nothing with the rest, so it is trained by itself, on frames with a known formation."""
    keys = ("xy", "ok", "team", "direction", "dt")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    def anchors(ms, step):
        return [(m, int(f)) for m in ms for f in np.flatnonzero((m.formation >= 0) & (m.det.sum(1) >= 6))[::step]]

    def pack(some, g=None):
        b = collate([sample(m, f, -1, g) for m, f in some])
        b["ok"] &= b["frame_ok"][..., None]
        return [b[k] for k in keys], b["y_formation"].reshape(-1)

    todo, check = anchors(train, 1), anchors(val, 12)
    held = [pack(check[i:i + 256]) for i in range(0, len(check), 256)]
    net = model.formation
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.03)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    best, kept = 1e9, None
    for s in range(steps):
        net.train()
        x, y = pack([todo[i] for i in rng.integers(0, len(todo), batch)], rng)
        loss = F.cross_entropy(net(*x)[0].flatten(0, 1), y, ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (s + 1) % 250 == 0 or s + 1 == steps:
            net.eval()
            with torch.no_grad():
                out = [(net(*x)[0].flatten(0, 1)[y >= 0], y[y >= 0]) for x, y in held]
            p, y = torch.cat([a for a, _ in out]), torch.cat([b for _, b in out])
            v = F.cross_entropy(p, y).item()
            if v < best:
                best, kept = v, {k: t.clone() for k, t in net.state_dict().items()}
            log(f"formation step {s + 1}/{steps} train {loss.item():.3f} val {v:.3f} right {(p.argmax(1) == y).float().mean():.3f}")
    if kept is not None:
        net.load_state_dict(kept)
    model.eval()


def fit(train, val, out: Path, epochs: int, batch: int = 64, lr: float = 2e-3, seed: int = 0, cfg=None, log=print) -> ContextModel:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ContextModel(cfg or ContextConfig())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.03)
    n_pass = sum(len(m.pass_anchors()) for m in train)
    steps = max(1, int(n_pass * 1.6) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps * epochs, pct_start=0.1)
    vb = [collate([sample(m, *a) for a in part]) for m in val
          for part in (m.pass_anchors()[i:i + 128] for i in range(0, len(m.pass_anchors()), 128))]
    vc = [collate([sample(m, *a, hide_ball=i % 2 == 1) for i, a in enumerate(part)]) for m in val
          for part in (m.context_anchors(80)[i:i + 128] for i in range(0, len(m.context_anchors(80)), 128))]
    best = 1e9
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        todo = [(m, *a) for m in train for a in m.pass_anchors(int(rng.integers(1, 9)))]
        ctx = [(m, *a) for m in train for a in m.context_anchors(1)]
        todo += [ctx[i] for i in rng.choice(len(ctx), min(len(ctx), int(n_pass * 0.6) + batch), replace=False)]
        order = rng.permutation(len(todo))
        tot: dict[str, float] = {}
        for s in range(steps):
            pick = [todo[i] for i in order[s * batch:(s + 1) * batch]]
            if not pick:
                break
            b = collate([sample(m, f, n, rng) for m, f, n in pick])
            fr, o = model(b, b["passer"])
            parts = losses(fr, o, b)
            loss = sum(parts.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                tot[k] = tot.get(k, 0) + v.item() / steps
        model.eval()
        with torch.no_grad():
            vals = [losses(*model(b, b["passer"]), b) for b in vb]
            vals2 = [losses(*model(b, b["passer"]), b) for b in vc]
        v = {k: float(np.mean([x[k].item() for x in (vals if k in ("pass", "target") else vals2)])) for k in tot}
        score = sum(v.values())
        if score < best:
            best = score
            model.save(out, epoch=ep + 1, matches=len(train), source="SkillCorner Open Data (MIT)")
        log(f"epoch {ep + 1}/{epochs} {time.time() - t0:.0f}s  train " + " ".join(f"{k} {x:.3f}" for k, x in tot.items())
            + f"\n    val {score:.3f}{' *' if score == best else ''}  " + " ".join(f"{k} {x:.3f}" for k, x in v.items()))
    model = ContextModel.load(out)
    fit_formation(model, train, val, 200 * epochs, seed, log=log)
    model.save(out, **model.meta)
    return model


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="videoanalyser-context-train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="opendata/data/matches")
    p.add_argument("--work", type=Path, required=True, help="folder for prepared matches, weights and the report")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--eval-only", action="store_true")
    a = p.parse_args(argv)
    (a.work / "matches").mkdir(parents=True, exist_ok=True)
    for d in sorted(x for x in a.data.iterdir() if x.is_dir()):
        out = a.work / "matches" / f"{d.name}.npz"
        tracking = d / f"{d.name}_tracking_extrapolated.jsonl"
        if out.exists():
            continue
        if tracking.stat().st_size < 1000:
            p.error(f"{tracking} is only a Git LFS pointer: run `git lfs pull` in the data repository")
        print("preparing", d.name, flush=True)
        prepare_match(d, tracking, out)
    train, val, test = split([Match(f) for f in sorted((a.work / "matches").glob("*.npz"))])
    weights = a.work / "context.pt"
    log = lambda s: print(s, flush=True)  # noqa: E731
    model = ContextModel.load(weights) if a.eval_only else fit(train, val, weights, a.epochs, cfg=ContextConfig(dim=a.dim), log=log)
    report = evaluate(model, train, test)
    report["parameters"] = sum(x.numel() for x in model.parameters())
    (a.work / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
