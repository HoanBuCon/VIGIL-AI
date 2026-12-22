"""Training and metrics of the desk-mate pair model.

Every batch is made of *real negative* pair windows, *synthetic leans* made from other real negatives on the
fly (``pair_synth``), a share of *away leans* as hard negatives (the same motion in the wrong direction),
and, when real positives are available (leave-one-pair-out, the demo model), a share of those.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from classroom_monitor.behavior_model.finetune import recall_at_far, roc_auc
from classroom_monitor.behavior_model.pair import head_gap, mirror_pairs
from classroom_monitor.behavior_model.pair_model import build_pair_model, count_parameters
from classroom_monitor.behavior_model.pair_synth import LeanConfig, lean_pairs
from classroom_monitor.behavior_model.view import CONF_MIN


def augment_pairs(x: torch.Tensor, gen: Optional[torch.Generator] = None, joint_drop: float = 0.05, max_rot_deg: float = 20.0,
                  max_scale: float = 0.1, noise: float = 0.01) -> torch.Tensor:
    """Augment normalised pairs ``[B, T, 2, 9, 3]``: mirror, rotation (rows of a room are slanted differently), scale, noise, joint dropout."""
    b, dev = x.shape[0], x.device

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=gen if gen is not None and gen.device == dev else None, device=dev)

    flip = rand(b) < 0.5
    x = torch.where(flip[:, None, None, None, None], mirror_pairs(x), x)
    ang = (rand(b) * 2 - 1) * math.radians(max_rot_deg)
    sc = 1.0 + (rand(b) * 2 - 1) * max_scale
    c, s = (torch.cos(ang) * sc)[:, None, None, None], (torch.sin(ang) * sc)[:, None, None, None]
    xy, conf = x[..., :2], x[..., 2]
    present = (conf >= CONF_MIN).to(x.dtype)
    xy = torch.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], dim=-1)
    xy = xy + torch.randn(xy.shape, device=dev) * noise
    present = present * (rand(b, 1, 2, x.shape[3]) >= joint_drop).to(x.dtype)
    return torch.cat([xy * present[..., None], (conf * present)[..., None]], dim=-1)


def pr_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Average precision of ``pos`` against ``neg`` (positives are the retrieved class)."""
    if not len(pos) or not len(neg):
        return float("nan")
    score = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-score, kind="mergesort")
    y, score = y[order], score[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    last = np.r_[score[1:] != score[:-1], True]  # one point per distinct score (ties together)
    return float((precision[last] * (np.diff(np.r_[0.0, tp[last]]) / len(pos))).sum())


@torch.no_grad()
def predict_pair(model: nn.Module, x: np.ndarray, device: torch.device, batch: int = 1024) -> np.ndarray:
    """Probabilities ``[N]`` of normalised pair windows ``[N, T, 2, 9, 3]``."""
    model.eval()
    xt = torch.as_tensor(np.asarray(x, dtype=np.float32))
    out = [torch.sigmoid(model(xt[i:i + batch].to(device)).float()).cpu() for i in range(0, len(xt), batch)]
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def train_pair(arch: str, neg_x: np.ndarray, real_pos_x: Optional[np.ndarray] = None, steps: int = 1500, batch: int = 128,
               real_share: float = 0.25, away_share: float = 0.15, lr: float = 2e-3, weight_decay: float = 1e-2, seed: int = 0,
               device: Optional[str] = None, lean_cfg: LeanConfig = LeanConfig(), log: Callable[[str], None] = print,
               val: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Tuple[nn.Module, Dict[str, object]]:
    """Train a pair model; returns the final-step model (no model selection) and its history.

    A batch is half positives (synthetic leans of random real negatives; ``real_share`` of the positives
    are real ones when ``real_pos_x`` is given) and half negatives (``away_share`` of them away leans).
    ``val`` = (negatives, synthetic leans) normalised windows, only for monitoring.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_pair_model(arch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15, anneal_strategy="cos")
    crit = nn.BCEWithLogitsLoss()
    n_pos = batch // 2
    n_real = int(round(n_pos * real_share)) if real_pos_x is not None and len(real_pos_x) else 0
    n_syn, n_away = n_pos - n_real, int(round((batch - n_pos) * away_share))
    history, run = [], 0.0
    for step in range(1, steps + 1):
        model.train()
        parts = [neg_x[rng.integers(0, len(neg_x), batch - n_pos - n_away)]]
        if n_away:
            parts.append(lean_pairs(neg_x[rng.integers(0, len(neg_x), n_away)], rng, lean_cfg, away=True)[0])
        syn = lean_pairs(neg_x[rng.integers(0, len(neg_x), n_syn)], rng, lean_cfg)[0]
        pos = [syn] + ([real_pos_x[rng.integers(0, len(real_pos_x), n_real)]] if n_real else [])
        xb = torch.from_numpy(np.concatenate(parts + pos).astype(np.float32)).to(dev)
        yb = torch.cat([torch.zeros(batch - n_pos), torch.ones(n_pos)]).to(dev)
        xb = augment_pairs(xb)
        loss = crit(model(xb).float(), yb * 0.95 + 0.025)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        if step % 250 == 0 or step == steps:
            row: Dict[str, float] = {"step": step, "loss": run / (250 if step % 250 == 0 else step % 250)}
            run = 0.0
            if val is not None:
                vn, vp = predict_pair(model, val[0], dev), predict_pair(model, val[1], dev)
                row["val_auc_synthetic"] = roc_auc(vp, vn)
            history.append(row)
            log("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
    config = {"arch": arch, "steps": steps, "batch": batch, "real_share": real_share if n_real else 0.0, "away_share": away_share, "lr": lr,
              "weight_decay": weight_decay, "seed": seed, "params": count_parameters(model), "lean": asdict(lean_cfg),
              "train_negatives": int(len(neg_x)), "train_real_positives": int(len(real_pos_x)) if real_pos_x is not None else 0}
    return model.eval(), {"config": config, "history": history}


# --------------------------------------------------------------------------- evaluation
def episode_recall(episodes: Sequence[dict], room: str, seat_a: np.ndarray, seat_b: np.ndarray, t_start_ms: np.ndarray, t_end_ms: np.ndarray,
                   score: np.ndarray, threshold: float) -> Dict[str, object]:
    """Share of the SUSPICIOUS episodes of ``room`` with at least one window of the seat's pair above ``threshold``.

    A window belongs to an episode if its middle lies inside it.  Episodes whose seat has no pair window
    inside are not evaluable and are left out of the share.
    """
    mid = (t_start_ms + t_end_ms) / 2000.0
    rows = []
    for e in episodes:
        if e["label"] != "SUSPICIOUS" or e["room"] != room:
            continue
        inside = ((seat_a == e["seat_code"]) | (seat_b == e["seat_code"])) & (mid >= e["start_s"]) & (mid <= e["end_s"])
        if not inside.any():
            rows.append({"id": e["id"], "seat": e["seat_code"][-2:], "windows": 0, "detected": None})
            continue
        rows.append({"id": e["id"], "seat": e["seat_code"][-2:], "windows": int(inside.sum()), "detected": bool((score[inside] > threshold).any()),
                     "share_above": float((score[inside] > threshold).mean())})
    ev = [r for r in rows if r["detected"] is not None]
    return {"episodes": len(rows), "evaluable": len(ev), "detected": int(sum(r["detected"] for r in ev)),
            "recall": float(np.mean([r["detected"] for r in ev])) if ev else float("nan"), "detail": rows}


def distance_scores(x: np.ndarray, pair_ref: Optional[np.ndarray] = None, mode: str = "mean") -> np.ndarray:
    """Baseline score of normalised pair windows: the closer the heads, the higher.

    ``mean`` / ``min`` = minus the window's mean / minimum head-to-head distance in shoulder widths;
    ``ratio`` = minus the window's mean distance over ``pair_ref`` (the pair's own median, a per-window array).
    Windows without a head pair in any frame score -inf.
    """
    gap = head_gap(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = np.nanmin(gap, axis=1) if mode == "min" else np.nanmean(gap, axis=1)
    if mode == "ratio":
        d = d / np.maximum(pair_ref, 1e-3)
    return np.where(np.isfinite(d), -d, -np.inf)


def rates_at(pos: np.ndarray, neg: np.ndarray, threshold: float) -> Dict[str, float]:
    return {"recall": float((pos > threshold).mean()) if len(pos) else float("nan"),
            "false_alarm": float((neg > threshold).mean()) if len(neg) else float("nan")}


__all__ = ["augment_pairs", "distance_scores", "episode_recall", "pr_auc", "predict_pair", "rates_at", "recall_at_far", "roc_auc", "train_pair"]
