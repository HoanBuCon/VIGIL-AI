"""Windowing, augmentation, view sampling / fitting and dataset build of the behaviour model (synthetic data only)."""

from __future__ import annotations

import numpy as np

from classroom_monitor.behavior_model.dataset import (
    MIRROR_PERM, ViewSampler, build_split, change_speed, clean_sequence, make_windows, mirror)
from classroom_monitor.behavior_model.ntu_source import NtuCache
from classroom_monitor.behavior_model.skeleton import JOINTS, WINDOW
from classroom_monitor.behavior_model.view import View, normalise, project
from classroom_monitor.behavior_model.view_fit import SeatView, fit_seat_view, project_normalised

J = {n: i for i, n in enumerate(JOINTS)}


def _body(t: int = 1) -> np.ndarray:
    b = np.zeros((t, 9, 3), dtype=np.float32)
    b[:, J["head"]] = (0, 0.25, -0.03)
    b[:, J["l_shoulder"]] = (0.15, 0, 0)
    b[:, J["r_shoulder"]] = (-0.15, 0, 0)
    b[:, J["l_elbow"]] = (0.19, -0.19, -0.04)
    b[:, J["r_elbow"]] = (-0.19, -0.19, -0.04)
    b[:, J["l_wrist"]] = (0.08, -0.19, -0.2)
    b[:, J["r_wrist"]] = (-0.08, -0.19, -0.2)
    b[:, J["l_hip"]] = (0.07, -0.45, 0)
    b[:, J["r_hip"]] = (-0.07, -0.45, 0)
    return b


def _ramp(t: int) -> np.ndarray:
    """A clip whose x coordinate of every joint grows with the frame index (frame number = x * 100)."""
    s = _body(t)
    s[..., 0] += np.arange(t, dtype=np.float32)[:, None] * 0.01
    return s


def test_short_clip_is_edge_held_inside_one_window():
    clip = _ramp(10)
    w = make_windows(clip, np.random.default_rng(0))
    assert w.shape == (1, WINDOW, 9, 3)
    frame = np.rint((w[0, :, 0, 0] - 0.0) / 0.01).astype(int)  # head x = frame index (+0 at t=0)
    assert frame[0] == 0 and frame[-1] == 9  # held first and last pose
    assert (np.diff(frame) >= 0).all()
    assert set(frame) == set(range(10))  # all clip frames present


def test_short_clip_offset_is_random():
    firsts = {int(np.argmax(make_windows(_ramp(10), np.random.default_rng(s))[0, :, 0, 0] > 0.001)) for s in range(30)}
    assert len(firsts) > 3


def test_long_clip_windows_every_stride_and_capped():
    w = make_windows(_ramp(45), np.random.default_rng(0))
    assert w.shape[0] == 4  # starts 0, 5, 10, 15
    assert np.isclose(w[1, 0, 0, 0], 0.05)
    w = make_windows(_ramp(120), np.random.default_rng(0))
    assert w.shape[0] == 6
    starts = np.rint(w[:, 0, 0, 0] / 0.01).astype(int)
    assert (np.diff(starts) > 0).all() and (starts % 5 == 0).all()


def test_mirror_swaps_left_right_and_negates_x():
    s = _body(3)
    m = mirror(s)
    assert np.allclose(m[:, J["l_shoulder"]], s[:, J["r_shoulder"]] * np.array([-1, 1, 1]))
    assert np.allclose(m[:, J["r_elbow"]], s[:, J["l_elbow"]] * np.array([-1, 1, 1]))
    assert np.allclose(m[:, J["head"], 0], 0)
    assert (m[:, J["l_shoulder"], 0] > 0).all()  # left shoulder stays on +X
    assert np.allclose(mirror(m), s)
    assert sorted(MIRROR_PERM.tolist()) == list(range(9))


def test_change_speed_length_and_endpoints():
    s = _ramp(31)
    fast = change_speed(s, 1.25)
    assert len(fast) < len(s) and np.isclose(fast[0, 0, 0], s[0, 0, 0])
    assert len(change_speed(s, 0.8)) > len(s)


def test_clean_sequence_filters_glitches_and_thin_clips():
    s = _body(10)
    s[3, J["l_wrist"]] = (5, 5, 5)
    out = clean_sequence(s)
    assert out is not None and len(out) == 9
    assert clean_sequence(_body(4)) is None
    narrow = _body(10)
    narrow[:, J["l_shoulder"], 0], narrow[:, J["r_shoulder"], 0] = 0.05, -0.05
    assert clean_sequence(narrow) is None


def test_view_sampler_stays_in_jittered_ranges():
    seats = [SeatView("r", "a", 30, -40, 5, 0.1, (0, 0), 50), SeatView("r", "b", 80, 10, -20, 0.1, (0, 0), 50)]
    sampler = ViewSampler(seats)
    rng = np.random.default_rng(1)
    used = set()
    for _ in range(300):
        k, v = sampler.sample(rng)
        used.add(k)
        s = seats[k]
        assert abs(v.elevation - s.elevation) <= 5 + 1e-6 and 0 <= v.elevation <= 89
        assert abs(v.azimuth - s.azimuth) <= 10 + 1e-6
        assert abs(v.roll - s.roll) <= 5 + 1e-6
    assert used == {0, 1}


def test_fit_recovers_known_view():
    pose = _body()[0].astype(np.float64)
    truth = View(elevation=40, azimuth=-25, roll=8)
    target = project_normalised(pose, truth.elevation, truth.azimuth, truth.roll)[0]
    # same as view.project + normalise on the real code path
    via_project = normalise(project(_body(), truth))[0]
    assert np.allclose(target, via_project, atol=1e-4)
    fit, res = fit_seat_view(pose, target, np.ones(9))
    assert abs(fit.elevation - 40) <= 3 and abs(fit.azimuth + 25) <= 3 and abs(fit.roll - 8) <= 3
    assert res < 0.02


def test_fit_ignores_wrists():
    pose = _body()[0].astype(np.float64)
    target = project_normalised(pose, 50, 10, -5)[0]
    target[J["l_wrist"]] += 3.0  # a wrist far away must not move the fit
    fit, _ = fit_seat_view(pose, target, np.ones(9))
    assert abs(fit.elevation - 50) <= 3 and abs(fit.azimuth - 10) <= 3


def _tiny_cache() -> NtuCache:
    seqs = [_body(12), _ramp(40), _body(20)]
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs])])
    return NtuCache(np.concatenate(seqs), offsets, np.array([11, 28, 5], np.int16), np.array([0, 1, 2], np.int8),
                    np.array([1, 2, 3], np.int16), np.array([True, True, False]))


def _tiny_noise():
    from classroom_monitor.behavior_model.view import NoiseModel
    return NoiseModel(jitter=np.full(9, 0.005, np.float32), bin_edges=np.array([40, 60], np.float32),
                      missing_rate=np.full((3, 9), 0.05, np.float32), run_length=np.full(9, 2.0, np.float32),
                      conf_quantiles=np.tile(np.linspace(0.3, 0.9, 11, dtype=np.float32), (9, 1)),
                      width_quantiles=np.linspace(30, 80, 101, dtype=np.float32),
                      seats=np.array([[50, 0.5, 0.5], [70, 0.3, 0.7]], np.float32))


def test_build_split_shapes_labels_and_determinism():
    cache = _tiny_cache()
    sampler = ViewSampler([SeatView("r", "a", 40, -10, 5, 0.1, (0, 0), 50)])
    clips = np.flatnonzero(cache.is_train)
    a = build_split(cache, clips, sampler, _tiny_noise(), 3, True, seed=7)
    b = build_split(cache, clips, sampler, _tiny_noise(), 3, True, seed=7)
    assert a.X.shape[1:] == (WINDOW, 9, 3) and a.X.dtype == np.float32
    assert np.array_equal(a.X, b.X) and np.array_equal(a.view, b.view)
    assert set(a.y.tolist()) == {0, 1} and set(a.clip.tolist()) == {0, 1}
    assert (a.y[a.clip == 1] == 1).all() and (a.a_number[a.clip == 1] == 28).all()
    assert len(a.y) >= 3 * 2  # every view of a clip gives at least one window
    val = build_split(cache, np.array([2]), sampler, _tiny_noise(), 2, False, seed=1)
    assert len(val.y) == 2 and not val.mirrored.any() and (val.speed == 1).all()
