"""Behaviour model: features, both networks and a tiny training run (CPU, random data)."""

import numpy as np
import pytest
import torch

from classroom_monitor.behavior_model.model import (NUM_FEATURES, SkeletonGCN, SkeletonGRU, count_parameters,
                                                    features_from_pixels)
from classroom_monitor.behavior_model.skeleton import GROUPS
from classroom_monitor.behavior_model.train import augment, class_weights, metrics_from_confusion, normalise_all

B, T, V = 4, 30, 9


def _windows(n: int = B, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.array([[0, -60], [-40, 0], [40, 0], [-60, 60], [60, 60], [-50, 110], [50, 110], [-30, 120], [30, 120]], np.float32)
    xy = base + rng.normal(0, 2, size=(n, T, V, 2)) + 500
    conf = rng.uniform(0.5, 1.0, size=(n, T, V, 1))
    return np.concatenate([xy, conf], axis=-1).astype(np.float32)


def test_feature_shape_and_missing_joints_are_zero():
    w = _windows()
    w[0, 5:12, 5] = 0.0  # left wrist missing for 7 frames
    f = features_from_pixels(w)
    assert f.shape == (B, NUM_FEATURES, T, V)
    assert torch.isfinite(f).all()
    assert (f[0, :, 5:12, 5] == 0).all()
    assert (f[0, :, 12, 5] != 0).any()  # present again afterwards
    assert (f[0, 2:4, 12, 5] == 0).all()  # ...but its first frame back has no velocity
    assert (f[0, 4:6, 12, 7] != 0).any()  # a bone to a present parent is kept


def test_models_forward_backward_shapes():
    f = features_from_pixels(_windows())
    for m in (SkeletonGCN(), SkeletonGRU()):
        m.train()
        out = m(f)
        assert out.shape == (B, len(GROUPS))
        assert m.embed(f).shape == (B, m.embed_dim)
        out.sum().backward()
        assert all(p.grad is not None for p in m.parameters())


def test_gcn_is_small():
    assert count_parameters(SkeletonGCN()) < 1_000_000


def test_augment_keeps_missing_joints_zero():
    w = _windows()
    w[0, :, 3] = 0
    x = torch.from_numpy(normalise_all(w))
    out = augment(x, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and (out[0, :, 3] == 0).all()


def test_class_weights_and_metrics():
    w = class_weights(np.array([0] * 90 + [1] * 10))
    assert w[1] > w[0] and w[2:].eq(0).all()
    cm = np.zeros((len(GROUPS),) * 2, dtype=np.int64)
    cm[0, 0], cm[1, 1], cm[1, 0] = 5, 3, 1
    assert metrics_from_confusion(cm)["accuracy"] == pytest.approx(8 / 9)


@pytest.mark.parametrize("arch", [SkeletonGCN, SkeletonGRU])
def test_two_steps_reduce_loss_on_separable_toy(arch):
    torch.manual_seed(0)
    n = 32
    w = _windows(n)
    y = torch.arange(n) % 2
    w[y.numpy() == 1, :, 0, 1] -= 40  # class 1 holds the head higher
    f = features_from_pixels(w)
    m = arch(num_classes=2)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    crit = torch.nn.CrossEntropyLoss()

    def loss_now() -> torch.Tensor:
        torch.manual_seed(1)  # same dropout mask each time; train mode so BatchNorm uses batch statistics
        return crit(m(f), y)

    m.train()
    before = loss_now().item()
    for _ in range(2):
        opt.zero_grad()
        loss_now().backward()
        opt.step()
    with torch.no_grad():
        assert loss_now().item() < before
