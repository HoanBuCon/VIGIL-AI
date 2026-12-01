"""Skeleton classifiers of the behaviour model: an ST-GCN-style network and a GRU baseline.

Both read the same per-frame, per-joint features (``build_features``), computed from the
window-normalised pose of ``view.normalise``.  The GRU exists only to show in the report what
the skeleton graph adds over a plain sequence model on the same input.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch import nn

from classroom_monitor.behavior_model.skeleton import BONES, FPS, GROUPS, NUM_JOINTS
from classroom_monitor.behavior_model.view import CONF_MIN, normalise

FEATURE_VERSION = "v1"
HEAD, L_SHO, R_SHO = 0, 1, 2
# Parent of each joint for the bone-vector channel.  Shoulders hang from the mid-shoulder point
# (-1 below) so that the head and both shoulders are measured from the body axis, not from each other.
PARENT = (-1, -1, -1, 1, 2, 3, 4, 1, 2)
NUM_FEATURES = 7  # x, y, vx, vy, bone x, bone y, conf


def build_features(x: torch.Tensor) -> torch.Tensor:
    """Normalised windows ``[B, T, 9, 3]`` (x, y, conf) to features ``[B, 7, T, 9]`` (channels, time, joints).

    Channels: position, velocity (per second, difference with the previous frame), bone vector
    to the parent joint, confidence.  Missing joints (conf < 0.3) are zero in every channel, and
    a velocity or bone is zero when either end is missing, so no stale value reaches the model.
    """
    xy, conf = x[..., :2], x[..., 2]
    mask = (conf >= CONF_MIN).to(x.dtype)
    xy = xy * mask[..., None]

    vel = torch.zeros_like(xy)
    both = mask[:, 1:] * mask[:, :-1]
    vel[:, 1:] = (xy[:, 1:] - xy[:, :-1]) * both[..., None] * FPS

    sho = mask[:, :, L_SHO:R_SHO + 1]  # [B, T, 2]
    mid = (xy[:, :, L_SHO] + xy[:, :, R_SHO]) / sho.sum(-1, keepdim=True).clamp(min=1.0)
    has_mid = (sho.sum(-1) > 0).to(x.dtype)
    cols, ok = [], []
    for j, p in enumerate(PARENT):
        if p < 0:
            cols.append(mid)
            ok.append(has_mid * mask[:, :, j])
        else:
            cols.append(xy[:, :, p])
            ok.append(mask[:, :, p] * mask[:, :, j])
    parent_xy = torch.stack(cols, dim=2)
    bone = (xy - parent_xy) * torch.stack(ok, dim=2)[..., None]
    bone = bone * mask[..., None]

    feat = torch.cat([xy, vel, bone, (conf * mask)[..., None]], dim=-1)  # [B, T, 9, 7]
    return feat.permute(0, 3, 1, 2).contiguous()


def features_from_pixels(windows: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    """Pixel windows ``[N, T, 9, 3]`` (as in the npz files) to model features, via ``view.normalise``."""
    arr = np.asarray(windows, dtype=np.float32)
    xn = np.stack([normalise(w) for w in arr])
    return build_features(torch.from_numpy(xn).to(device))


def adjacency() -> np.ndarray:
    """Symmetrically normalised adjacency of the 9-joint graph with self-loops, ``[9, 9]``."""
    a = np.eye(NUM_JOINTS, dtype=np.float32)
    for i, j in BONES:
        a[i, j] = a[j, i] = 1.0
    d = a.sum(1) ** -0.5
    return (d[:, None] * a * d[None, :]).astype(np.float32)


class STGCNBlock(nn.Module):
    """Spatial graph convolution, then a temporal convolution along the frames, with a residual."""

    def __init__(self, cin: int, cout: int, stride: int = 1, dropout: float = 0.1, kernel: int = 9) -> None:
        super().__init__()
        self.spatial = nn.Conv2d(cin, cout, 1)
        self.bn1 = nn.BatchNorm2d(cout)
        self.temporal = nn.Sequential(
            nn.Conv2d(cout, cout, (kernel, 1), (stride, 1), (kernel // 2, 0)),
            nn.BatchNorm2d(cout), nn.Dropout(dropout))
        if cin == cout and stride == 1:
            self.res: nn.Module = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        y = torch.einsum("bctv,vw->bctw", self.spatial(x), adj)
        y = self.temporal(self.act(self.bn1(y)))
        return self.act(y + self.res(x))


class SkeletonGCN(nn.Module):
    """Small ST-GCN: six blocks 32-32-64-64-128-128, global average pooling, linear head."""

    def __init__(self, num_classes: int = len(GROUPS), in_channels: int = NUM_FEATURES, dropout: float = 0.25,
                 channels: Tuple[int, ...] = (32, 32, 64, 64, 128, 128), strides: Tuple[int, ...] = (1, 1, 2, 1, 2, 1)) -> None:
        super().__init__()
        self.register_buffer("adj", torch.from_numpy(adjacency()))
        # Learned per-edge importance, multiplied onto the fixed adjacency (as in ST-GCN)
        self.edge_weight = nn.Parameter(torch.ones(len(channels), NUM_JOINTS, NUM_JOINTS))
        self.data_bn = nn.BatchNorm1d(in_channels * NUM_JOINTS)
        blocks, cin = [], in_channels
        for cout, s in zip(channels, strides):
            blocks.append(STGCNBlock(cin, cout, s, dropout=0.1))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(cin, num_classes)
        self.embed_dim = cin

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Features ``[B, C, T, V]`` to the pooled embedding ``[B, 128]``."""
        b, c, t, v = x.shape
        x = self.data_bn(x.permute(0, 1, 3, 2).reshape(b, c * v, t)).reshape(b, c, v, t).permute(0, 1, 3, 2)
        for blk, w in zip(self.blocks, self.edge_weight):
            x = blk(x, self.adj * w)
        return x.mean(dim=(2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.embed(x)))


class SkeletonGRU(nn.Module):
    """Baseline: bidirectional 2-layer GRU over the flattened per-frame features (no skeleton graph)."""

    def __init__(self, num_classes: int = len(GROUPS), in_channels: int = NUM_FEATURES, hidden: int = 128,
                 dropout: float = 0.25) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_channels * NUM_JOINTS)
        self.gru = nn.GRU(in_channels * NUM_JOINTS, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, num_classes)
        self.embed_dim = 2 * hidden

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, v = x.shape
        seq = self.norm(x.permute(0, 2, 1, 3).reshape(b, t, c * v))
        out, _ = self.gru(seq)
        return out.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.embed(x)))


def build_model(arch: str, **kwargs) -> nn.Module:
    if arch == "gcn":
        return SkeletonGCN(**kwargs)
    if arch == "gru":
        return SkeletonGRU(**kwargs)
    raise ValueError(f"unknown arch {arch!r} (gcn or gru)")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
