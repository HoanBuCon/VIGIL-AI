"""View projection, input normalisation and noise model of the behaviour model (synthetic data only)."""

from __future__ import annotations

import numpy as np

from classroom_monitor.behavior_model.skeleton import JOINTS
from classroom_monitor.behavior_model.view import NoiseModel, View, _runs, normalise, project, seat_reference_poses

J = {n: i for i, n in enumerate(JOINTS)}


def _body() -> np.ndarray:
    """One frame, body frame: +X person's left, +Y up, facing -Z."""
    b = np.zeros((1, 9, 3))
    b[0, J["head"]] = (0, 0.25, 0)
    b[0, J["l_shoulder"]] = (0.2, 0, 0)
    b[0, J["r_shoulder"]] = (-0.2, 0, 0)
    b[0, J["l_elbow"]] = (0.25, -0.25, -0.1)
    b[0, J["r_elbow"]] = (-0.25, -0.25, -0.1)
    b[0, J["l_wrist"]] = (0.15, -0.3, -0.3)
    b[0, J["r_wrist"]] = (-0.15, -0.3, -0.3)
    b[0, J["l_hip"]] = (0.12, -0.5, 0)
    b[0, J["r_hip"]] = (-0.12, -0.5, 0)
    return b


def test_front_view_left_shoulder_on_image_right_and_head_above():
    p = project(_body(), View(elevation=0, azimuth=0, roll=0, scale=100))[0]
    assert p[J["l_shoulder"], 0] > p[J["r_shoulder"], 0]
    assert p[J["head"], 1] < p[J["l_shoulder"], 1]
    assert np.isclose(p[J["l_shoulder"], 0] - p[J["r_shoulder"], 0], 40, atol=1e-3)


def test_elevation_shortens_vertical_head_shoulder():
    flat = project(_body(), View(elevation=0, scale=100))[0]
    tilt = project(_body(), View(elevation=60, scale=100))[0]
    dy0 = flat[J["l_shoulder"], 1] - flat[J["head"], 1]
    dy60 = tilt[J["l_shoulder"], 1] - tilt[J["head"], 1]
    assert abs(dy60 / dy0 - 0.5) < 0.01  # cos 60


def test_side_view_overlaps_shoulders():
    p = project(_body(), View(elevation=0, azimuth=90, scale=100))[0]
    assert abs(p[J["l_shoulder"], 0] - p[J["r_shoulder"], 0]) < 1e-3
    assert p[J["head"], 1] < p[J["l_shoulder"], 1]


def test_roll_rotates_image():
    a = project(_body(), View(elevation=0, roll=0, scale=100))[0]
    b = project(_body(), View(elevation=0, roll=90, scale=100))[0]
    assert abs(a[J["l_shoulder"], 0] - a[J["r_shoulder"], 0]) > 30
    assert abs(b[J["l_shoulder"], 0] - b[J["r_shoulder"], 0]) < 1e-3


def _seq(t: int = 30) -> np.ndarray:
    xy = project(np.repeat(_body(), t, axis=0), View(elevation=40, scale=300))
    return np.concatenate([xy + np.array([900.0, 500.0]), np.full((t, 9, 1), 0.9)], axis=-1).astype(np.float32)


def test_normalise_invariant_to_translation_and_scale():
    s = _seq()
    s[:, :, :2] += np.random.default_rng(0).normal(0, 1.0, s[:, :, :2].shape)
    moved = s.copy()
    moved[..., :2] = moved[..., :2] * 1.7 + np.array([-300.0, 120.0])
    n0 = normalise(s)
    assert np.allclose(n0, normalise(moved), atol=1e-3)
    width = np.linalg.norm(n0[:, J["l_shoulder"], :2] - n0[:, J["r_shoulder"], :2], axis=-1)
    assert abs(np.median(width) - 1) < 1e-4


def test_normalise_handles_missing_joints():
    s = _seq()
    s[5:10, J["l_wrist"]] = 0
    s[:, J["l_hip"], 2] = 0
    s[3] = 0  # whole frame lost
    n = normalise(s)
    assert np.isfinite(n).all()
    assert (n[5:10, J["l_wrist"], :2] == 0).all() and (n[:, J["l_hip"], :2] == 0).all()
    assert np.isfinite(normalise(np.zeros((10, 9, 3)))).all()


def _fake_real(tmp_path, rng, seats: int = 6, t: int = 300):
    kp = np.zeros((seats, t, 9, 3), dtype=np.float32)
    for s in range(seats):
        base = project(_body(), View(elevation=40, scale=(60 + 20 * s) / 0.4))[0]
        kp[s, :, :, :2] = base + np.array([300 + 200 * s, 300 + 80 * s]) + rng.normal(0, 1.0, (t, 9, 2))
        kp[s, :, :, 2] = rng.uniform(0.4, 1.0, (t, 9))
        kp[s, rng.random((t, 9)) < 0.15, :] = 0
    path = tmp_path / "room.npz"
    np.savez(path, seat_codes=np.array([f"S{i}" for i in range(seats)]), keypoints=kp,
             head=np.full((seats, t, 2), np.nan, np.float32), state=np.full((seats, t), 2, np.int8),
             t_ms=np.arange(t) * 100.0)
    return path


def test_noise_model_fit_apply_and_json(tmp_path):
    path = _fake_real(tmp_path, np.random.default_rng(1))
    model = NoiseModel.fit([path])
    assert model.jitter.shape == (9,) and (model.jitter > 0).all()
    assert model.missing_rate.shape == (3, 9)
    assert (model.missing_rate > 0.05).all() and (model.missing_rate < 0.4).all()
    model.save(tmp_path / "n.json")
    again = NoiseModel.load(tmp_path / "n.json")
    assert np.allclose(again.missing_rate, model.missing_rate) and np.allclose(again.seats, model.seats)

    seq = project(np.repeat(_body(), 30, axis=0), View(elevation=50, scale=1.0))
    out = again.apply(seq, np.random.default_rng(2))
    assert out.shape == (30, 9, 3) and out.dtype == np.float32
    miss = out[..., 2] == 0
    assert miss.any() and (out[miss] == 0).all()
    assert ((out[~miss, 2] >= 0.3) & (out[~miss, 2] <= 1.0)).all()
    assert (out[~miss, 0] > 0).all() and (out[~miss, 0] < 1920).all()

    refs = seat_reference_poses([path])
    assert len(refs) == 6 and refs[0].pose.shape == (9, 2)
    assert refs[0].pose[J["head"], 1] < 0  # head above the shoulders (y down)


def test_dropout_mean_run_length_matches_target(tmp_path):
    model = NoiseModel.fit([_fake_real(tmp_path, np.random.default_rng(3))])
    model.run_length = np.full(9, 4.0, dtype=np.float32)
    miss = model.dropout_chain(np.full(9, 0.2), 20000, np.random.default_rng(4))
    lengths = np.concatenate([_runs(miss[:, j]) for j in range(9)])
    assert abs(np.mean(lengths) - 4.0) < 0.3
    assert abs(miss.mean() - 0.2) < 0.03
