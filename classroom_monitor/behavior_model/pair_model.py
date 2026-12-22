"""Desk-mate pair classifiers: a GRU over pair features and an 18-node ST-GCN, both with one logit out.

Input of both is a normalised pair window ``[B, T, 2, 9, 3]`` (``pair.normalise_pair_batch``); output is
the logit of "one is leaning towards the other" (positive = the SUSPICIOUS pair windows of the demo).

* ``PairGRU``: per-frame features (both people's joints plus the relations that matter: head-to-head
  vector and distance, each head's offset from its own mid-shoulder and how far it points towards the
  partner, the shoulder distance) into a bidirectional GRU.  The relations are given, not learned, so a
  few thousand windows are enough.
* ``PairGCN``: the 9-joint graphs of the two people joined by cross edges (head-head, shoulder-shoulder,
  wrist-wrist), the ST-GCN blocks of ``model.py`` on 18 nodes.  Position of a joint in the pair frame is
  the only way it sees the partner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple, Union

import numpy as np
import torch
from torch import nn

from classroom_monitor.behavior_model.model import NUM_FEATURES, STGCNBlock, adjacency, build_features
from classroom_monitor.behavior_model.skeleton import FPS, NUM_JOINTS
from classroom_monitor.behavior_model.view import CONF_MIN, HEAD, L_SHO, R_SHO

PAIR_FEATURE_VERSION = "pair-v1"
NUM_PAIR_FEATURES = 72  # 54 joints + 4 head-head + 3 shoulder-shoulder + 8 head offsets + 3 rates, see ``pair_features``


def pair_features(x: torch.Tensor) -> torch.Tensor:
    """Normalised pairs ``[B, T, 2, 9, 3]`` to per-frame features ``[B, T, NUM_PAIR_FEATURES]``.

    Missing joints are zero in every feature that uses them, and a relation is zero when either end is missing.
    """
    b, t = x.shape[:2]
    xy, conf = x[..., :2], x[..., 2]
    m = (conf >= CONF_MIN).to(x.dtype)  # [B, T, 2, 9]
    xy = xy * m[..., None]
    feats = [xy.reshape(b, t, -1), (conf * m).reshape(b, t, -1)]  # 36 + 18

    sho_n = m[..., L_SHO] + m[..., R_SHO]  # [B, T, 2]
    mid = (xy[..., L_SHO, :] + xy[..., R_SHO, :]) / sho_n.clamp(min=1.0)[..., None]  # [B, T, 2, 2]
    has_mid = (sho_n > 0).to(x.dtype)
    head = xy[..., HEAD, :]
    has_head = m[..., HEAD]

    both_head = has_head[:, :, 0] * has_head[:, :, 1]
    hh = (head[:, :, 1] - head[:, :, 0]) * both_head[..., None]  # head-to-head vector
    hh_d = hh.norm(dim=-1, keepdim=True)
    feats += [hh, hh_d, both_head[..., None]]  # 4 -> hh(2) + d(1) + valid(1)

    both_mid = has_mid[:, :, 0] * has_mid[:, :, 1]
    mv = (mid[:, :, 1] - mid[:, :, 0]) * both_mid[..., None]
    mv_d = mv.norm(dim=-1, keepdim=True)
    feats += [mv, mv_d]  # 3

    off_ok = has_head * has_mid
    off = (head - mid) * off_ok[..., None]  # [B, T, 2, 2] head from its own mid-shoulder
    u = torch.stack([mid[:, :, 1] - mid[:, :, 0], mid[:, :, 0] - mid[:, :, 1]], dim=2)  # towards the partner
    u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-3) * both_mid[:, :, None, None]
    lean = (off * u).sum(-1) * off_ok  # [B, T, 2] offset of the head towards the partner
    partner_mid = torch.stack([mid[:, :, 1], mid[:, :, 0]], dim=2)
    d_partner = (head - partner_mid).norm(dim=-1) * has_head * torch.stack([has_mid[:, :, 1], has_mid[:, :, 0]], dim=2)
    feats += [off.reshape(b, t, 4), lean, d_partner]  # 4 + 2 + 2

    # change of the relations over time (per second)
    rel = torch.cat([hh_d, lean], dim=-1)  # [B, T, 3]
    dv = torch.zeros_like(rel)
    ok = both_head * both_mid
    pair_ok = torch.cat([ok[..., None], (off_ok * both_mid[..., None])], dim=-1)  # [B, T, 3]
    dv[:, 1:] = (rel[:, 1:] - rel[:, :-1]) * (pair_ok[:, 1:] * pair_ok[:, :-1]) * FPS
    feats += [dv]  # 3
    return torch.cat(feats, dim=-1)


class PairGRU(nn.Module):
    """Linear embedding, 2-layer bidirectional GRU, mean + max pooling, one logit."""

    def __init__(self, in_features: int = NUM_PAIR_FEATURES, embed: int = 64, hidden: int = 96, dropout: float = 0.25) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_features, embed), nn.LayerNorm(embed), nn.GELU())
        self.gru = nn.GRU(embed, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(self.embed(pair_features(x)))
        pooled = torch.cat([out.mean(1), out.amax(1)], dim=-1)
        return self.head(self.drop(pooled))[:, 0]


def pair_adjacency() -> np.ndarray:
    """Normalised adjacency (with self-loops) of the two 9-joint graphs plus the cross edges, ``[18, 18]``."""
    n = NUM_JOINTS
    a = np.zeros((2 * n, 2 * n), dtype=np.float32)
    a[:n, :n] = a[n:, n:] = (adjacency() > 0).astype(np.float32)
    cross = [(HEAD, HEAD), (L_SHO, L_SHO), (L_SHO, R_SHO), (R_SHO, L_SHO), (R_SHO, R_SHO), (5, 5), (5, 6), (6, 5), (6, 6)]  # + wrists
    for i, j in cross:
        a[i, n + j] = a[n + j, i] = 1.0
    d = a.sum(1) ** -0.5
    return (d[:, None] * a * d[None, :]).astype(np.float32)


class PairGCN(nn.Module):
    """ST-GCN on 18 nodes: blocks 32-32-64-64-96-96, global average pooling, one logit."""

    def __init__(self, in_channels: int = NUM_FEATURES, dropout: float = 0.25, channels: Tuple[int, ...] = (32, 32, 64, 64, 96, 96),
                 strides: Tuple[int, ...] = (1, 1, 2, 1, 2, 1)) -> None:
        super().__init__()
        v = 2 * NUM_JOINTS
        self.register_buffer("adj", torch.from_numpy(pair_adjacency()))
        self.edge_weight = nn.Parameter(torch.ones(len(channels), v, v))
        self.data_bn = nn.BatchNorm1d(in_channels * v)
        blocks, cin = [], in_channels
        for cout, s in zip(channels, strides):
            blocks.append(STGCNBlock(cin, cout, s, dropout=0.1))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(cin, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = torch.cat([build_features(x[:, :, 0]), build_features(x[:, :, 1])], dim=-1)  # [B, 7, T, 18]
        b, c, t, v = f.shape
        f = self.data_bn(f.permute(0, 1, 3, 2).reshape(b, c * v, t)).reshape(b, c, v, t).permute(0, 1, 3, 2)
        for blk, w in zip(self.blocks, self.edge_weight):
            f = blk(f, self.adj * w)
        return self.head(self.drop(f.mean(dim=(2, 3))))[:, 0]


def build_pair_model(arch: str) -> nn.Module:
    if arch == "gru":
        return PairGRU()
    if arch == "gcn":
        return PairGCN()
    raise ValueError(f"unknown arch {arch!r} (gru or gcn)")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_pair_checkpoint(model: nn.Module, config: Dict[str, Any], path: Union[Path, str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "config": config,
                "feature_version": PAIR_FEATURE_VERSION}, path)


def load_pair_model(path: Union[Path, str], device: Union[str, torch.device] = "cpu") -> Tuple[nn.Module, Dict[str, Any]]:
    """``(eval-mode model, config)`` of a checkpoint written by ``save_pair_checkpoint``."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("feature_version") != PAIR_FEATURE_VERSION:
        raise ValueError(f"{path}: feature version {ck.get('feature_version')} != {PAIR_FEATURE_VERSION}")
    cfg = dict(ck["config"])
    model = build_pair_model(cfg["arch"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), cfg
