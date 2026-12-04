"""Synthetic leans: positive pair windows made from negative real ones.

The real cheating of the demo (desk-mates leaning over one paper, heads together) exists in one room
only, so a model for it cannot be tested on a room it was not shown positives of.  A lean is made
instead from a *real negative* pair window, so the people, the detector noise and the desk geometry
stay real; only the posture changes:

* a random onset and a smooth ramp over the window (and sometimes a release);
* the upper body (head, shoulders, elbows) of one person, or of both, rotates in the image around the
  mid-hip towards the partner, the head more than the shoulders (the head leads);
* the head travels a drawn share of the head-to-head gap, and is optionally lowered (looking at the paper);
* the wrists stay on the desk; small noise and a slow drift are added to everything that moves.

Magnitudes (``LeanConfig``) were set against aggregate statistics of the real positives only (see the
report of ``scripts/behavior_pair_eval.py``): how much the head-to-head distance shrinks, how far a head
sits from its own mid-shoulder towards the partner.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from classroom_monitor.behavior_model.pair import normalise_pairs
from classroom_monitor.behavior_model.view import CONF_MIN

HEAD, L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP = range(9)
NUM_J = 9
UPPER = (HEAD, L_SHO, R_SHO, L_ELB, R_ELB)  # rotate with the body (the head additionally)
FALLBACK_TORSO = 1.6  # mid-hip below the mid-shoulder, in shoulder widths, when no hip was seen


@dataclass(frozen=True)
class LeanConfig:
    both_prob: float = 0.35  # both people lean
    frac_single: Tuple[float, float] = (0.15, 0.60)  # share of the head gap the leaning head travels, one person leans
    frac_both: Tuple[float, float] = (0.10, 0.35)  # same for each head when both lean
    body_share: Tuple[float, float] = (0.30, 0.70)  # rotation of shoulders and elbows as a share of the head's
    lower: Tuple[float, float] = (-0.20, 0.25)  # head lowered (+, towards the desk edge of the image) in shoulder widths
    lower_prob: float = 0.6
    onset: Tuple[float, float] = (-25.0, 10.0)  # frame where the lean starts; before the window = leaned throughout (as the real episodes of 15-30 s)
    ramp: Tuple[float, float] = (4.0, 14.0)  # frames from upright to leaned
    release_prob: float = 0.2
    wobble: float = 0.3  # the lean breathes by up to this share
    noise: float = 0.015  # per frame and joint, shoulder widths
    drift: float = 0.03  # slow wander, shoulder widths


def _smoothstep(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _median_point(xy: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Median over frames of ``xy [B, T, 2]`` where ``ok [B, T]``; NaN where never present."""
    v = np.where(ok[..., None], xy, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slices are handled by the caller
        return np.nanmedian(v, axis=1)


def _rot(v: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rotate ``v [..., 2]`` by ``ang`` (broadcastable, radians, positive = clockwise on screen as y points down)."""
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], axis=-1)


def _moving_average(x: np.ndarray, width: int = 9) -> np.ndarray:
    """Centred moving average along axis 1 (edges padded by repetition)."""
    pad = width // 2
    p = np.concatenate([np.repeat(x[:, :1], pad, axis=1), x, np.repeat(x[:, -1:], pad, axis=1)], axis=1)
    c = np.cumsum(p, axis=1)
    c = np.concatenate([np.zeros_like(c[:, :1]), c], axis=1)
    return (c[:, width:] - c[:, :-width]) / width


def lean_pairs(x: np.ndarray, rng: np.random.Generator, cfg: LeanConfig = LeanConfig(), away: bool = False) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Leaning versions of normalised pair windows ``x [B, T, 2, 9, 3]`` (same shape, normalised again).

    With ``away`` the people lean *away* from each other instead (a hard negative: the same motion, the wrong way).

    Returns ``(leans, info)``; ``info`` holds ``leaner [B, 2]`` (who leans), ``profile [B, T, 2]``
    (0 upright .. 1 leaned) and ``travel [B, 2]`` (how far the head moves at full lean, shoulder widths).
    """
    x = np.asarray(x, dtype=np.float32)
    b, t = x.shape[:2]
    xy = x[..., :2].astype(np.float64).copy()
    pres = x[..., 2] >= CONF_MIN  # [B, T, 2, 9]

    head_med = np.stack([_median_point(xy[:, :, p, HEAD], pres[:, :, p, HEAD]) for p in (0, 1)], axis=1)  # [B, 2, 2]
    sho_ok = pres[..., L_SHO] & pres[..., R_SHO]
    sho_med = np.stack([_median_point((xy[:, :, p, L_SHO] + xy[:, :, p, R_SHO]) / 2, sho_ok[:, :, p]) for p in (0, 1)], axis=1)
    hip_ok = pres[..., L_HIP] & pres[..., R_HIP]
    hip_med = np.stack([_median_point((xy[:, :, p, L_HIP] + xy[:, :, p, R_HIP]) / 2, hip_ok[:, :, p]) for p in (0, 1)], axis=1)
    # fallbacks: no head -> above the shoulders; no shoulders -> below the head; no hips -> below the shoulders
    sho_med = np.where(np.isnan(sho_med), head_med + np.array([0.0, 0.6]), sho_med)
    head_med = np.where(np.isnan(head_med), sho_med - np.array([0.0, 0.6]), head_med)
    sho_med = np.where(np.isnan(sho_med), 0.0, sho_med)
    head_med = np.where(np.isnan(head_med), np.array([0.0, -0.6]), head_med)
    hip_med = np.where(np.isnan(hip_med), sho_med + np.array([0.0, FALLBACK_TORSO]), hip_med)

    gap_vec = head_med[:, 1] - head_med[:, 0]
    gap = np.clip(np.linalg.norm(gap_vec, axis=-1), 0.8, 3.0)  # [B]
    toward = np.stack([gap_vec, -gap_vec], axis=1) / np.maximum(np.linalg.norm(gap_vec, axis=-1), 1e-6)[:, None, None]  # [B, 2, 2]
    if away:
        toward = -toward

    # who leans, how far
    both = rng.random(b) < cfg.both_prob
    first = rng.integers(0, 2, b)
    leaner = np.stack([both | (first == 0), both | (first == 1)], axis=1)  # [B, 2]
    frac = np.where(both[:, None], rng.uniform(*cfg.frac_both, (b, 2)), rng.uniform(*cfg.frac_single, (b, 1)))
    travel = frac * gap[:, None]  # [B, 2]

    # rotation angle of the head: chord of the arc from the pivot, signed so that the head moves towards the partner
    r_head = head_med - hip_med  # [B, 2, 2]
    arm = np.maximum(np.linalg.norm(r_head, axis=-1), 0.5)
    theta = 2.0 * np.arcsin(np.clip(travel / (2.0 * arm), 0.0, 0.95))
    gain = ((_rot(r_head, theta) - r_head) * toward).sum(-1)
    theta = np.where(gain >= ((_rot(r_head, -theta) - r_head) * toward).sum(-1), theta, -theta)
    body = theta * rng.uniform(*cfg.body_share, (b, 2))
    dy = np.where(rng.random((b, 2)) < cfg.lower_prob, rng.uniform(*cfg.lower, (b, 2)), 0.0)

    # time profile of each person's lean
    t_idx = np.arange(t, dtype=np.float64)[None, :, None]
    base = rng.uniform(*cfg.onset, (b, 1, 1))
    onset = base + rng.uniform(-3.0, 3.0, (b, 1, 2))
    ramp = rng.uniform(*cfg.ramp, (b, 1, 1))
    s = _smoothstep((t_idx - onset) / ramp)
    release = rng.random((b, 1, 1)) < cfg.release_prob
    t_rel = onset + ramp + rng.uniform(8.0, 15.0, (b, 1, 1))
    s = np.where(release, s * (1.0 - _smoothstep((t_idx - t_rel) / ramp)), s)
    wob = rng.uniform(0.0, cfg.wobble, (b, 1, 1))
    period, phase = rng.uniform(8.0, 20.0, (b, 1, 1)), rng.uniform(0.0, 2 * np.pi, (b, 1, 1))
    s = s * (1.0 - wob * (0.5 + 0.5 * np.sin(2 * np.pi * t_idx / period + phase)))
    s = s * leaner[:, None, :]  # [B, T, 2]

    out = xy.copy()
    for p in (0, 1):
        pivot = hip_med[:, p][:, None, None, :]  # [B, 1, 1, 2]
        sp = s[:, :, p]  # [B, T]
        up = list(UPPER)
        rel = out[:, :, p, up] - pivot  # [B, T, 5, 2]
        moved = pivot + _rot(rel, (sp * body[:, p, None])[:, :, None])
        out[:, :, p, up] = moved
        # the head leads: its own, larger rotation and the extra lowering
        head_rel = xy[:, :, p, HEAD] - hip_med[:, p][:, None, :]
        out[:, :, p, HEAD] = hip_med[:, p][:, None, :] + _rot(head_rel, sp * theta[:, p, None])
        low = sp * dy[:, p, None]
        out[:, :, p, HEAD, 1] += low
        out[:, :, p, [L_SHO, R_SHO], 1] += 0.3 * low[:, :, None]
        out[:, :, p, [L_ELB, R_ELB], 1] += 0.15 * low[:, :, None]
        # wrists stay on the desk; they follow the shoulders a little
        shift = out[:, :, p, [L_SHO, R_SHO]].mean(2) - xy[:, :, p, [L_SHO, R_SHO]].mean(2)
        out[:, :, p, [L_WRI, R_WRI]] += 0.15 * shift[:, :, None]
        # noise and drift of what moves
        active = (sp > 0.02)[:, :, None, None]
        jitter = rng.normal(0.0, cfg.noise, out[:, :, p, :].shape)
        drift = _moving_average(rng.normal(0.0, cfg.drift * 3.0, out[:, :, p, :].reshape(b, t, -1).shape)).reshape(out[:, :, p, :].shape)
        joint_mask = np.zeros(NUM_J, dtype=bool)
        joint_mask[list(UPPER) + [L_WRI, R_WRI]] = True
        out[:, :, p, :] += (jitter + drift) * active * joint_mask[None, None, :, None]
    res = np.concatenate([out.astype(np.float32), x[..., 2:3]], axis=-1)
    res = np.where(pres[..., None], res, x)  # missing joints stay missing, at (0, 0)
    # re-normalise: the lean moved the window's own median centre and scale
    res = normalise_pairs(res, order=True)
    return res, {"leaner": leaner, "profile": s, "travel": travel}

