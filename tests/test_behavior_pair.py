"""Desk-mate pair model: pair finding, normalisation, labels, synthetic leans, models and scorer (CPU, tiny synthetic data)."""

import numpy as np
import pytest
import torch

from classroom_monitor.behavior_model.pair import (IGNORE, NEGATIVE, POSITIVE, find_pairs, head_gap, label_pair_windows, mirror_pairs,
                                                   normalise_pair, normalise_pair_batch, pair_windows)
from classroom_monitor.behavior_model.pair_model import (NUM_PAIR_FEATURES, PairGCN, PairGRU, build_pair_model, count_parameters, load_pair_model,
                                                         pair_adjacency, pair_features, save_pair_checkpoint)
from classroom_monitor.behavior_model.pair_scorer import PairScorer
from classroom_monitor.behavior_model.pair_synth import lean_pairs
from classroom_monitor.behavior_model.pair_train import augment_pairs, episode_recall, pr_auc, train_pair
from classroom_monitor.behavior_model.skeleton import WINDOW

T = 30
BASE = np.array([[0, -0.3], [-0.5, 0], [0.5, 0], [-0.7, 0.8], [0.7, 0.8], [-0.6, 1.4], [0.6, 1.4], [-0.4, 1.6], [0.4, 1.6]], np.float32)  # shoulder widths


def _box(cx: float, cy: float, w: float = 200.0, h: float = 220.0):
    return [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]]


def _pair_window(gap_px: float = 300.0, width_px: float = 80.0, n: int = 1, seed: int = 0) -> np.ndarray:
    """Pixel pair windows ``[n, T, 2, 9, 3]``: two people ``gap_px`` apart, shoulder width ``width_px``."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, T, 2, 9, 3), np.float32)
    for p, cx in enumerate((500.0, 500.0 + gap_px)):
        out[:, :, p, :, :2] = BASE * width_px + np.array([cx, 400.0]) + rng.normal(0, 1.0, (n, T, 9, 2))
        out[:, :, p, :, 2] = 0.9
    return out


# --------------------------------------------------------------------------- pairs
def test_find_pairs_side_by_side_desks():
    polys = {"A": _box(200, 300), "B": _box(400, 310), "C": _box(800, 300), "D": _box(1000, 295),
             "E": _box(210, 560), "F": _box(410, 560)}  # two desks in the front row, one desk behind A/B
    pairs = find_pairs(polys)
    assert {frozenset(p) for p in pairs} == {frozenset("AB"), frozenset("CD"), frozenset("EF")}
    assert all(polys[a][0][0] < polys[b][0][0] for a, b in pairs)  # left seat first


def test_find_pairs_never_pairs_front_and_back_or_far_seats():
    polys = {"A": _box(200, 300), "B": _box(210, 560), "C": _box(2000, 300)}
    assert find_pairs(polys) == []


def test_find_pairs_each_seat_in_one_pair():
    polys = {k: _box(200 + 150 * i, 300) for i, k in enumerate("ABC")}
    pairs = find_pairs(polys)
    seats = [s for p in pairs for s in p]
    assert len(seats) == len(set(seats))


# --------------------------------------------------------------------------- normalisation
def test_normalise_pair_centre_scale_and_order():
    w = _pair_window(gap_px=300.0, width_px=80.0)
    n = normalise_pair(w[0])
    assert n.shape == (T, 2, 9, 3)
    mid = (n[:, :, 1, :2] + n[:, :, 2, :2]) / 2
    assert np.allclose(mid.mean(axis=(0, 1)), 0.0, atol=0.05)  # centred on the midpoint of the mid-shoulders
    width = np.linalg.norm(n[:, :, 1, :2] - n[:, :, 2, :2], axis=-1)
    assert np.allclose(np.median(width), 1.0, atol=0.05)  # mean shoulder width = 1
    assert mid[:, 0, 0].mean() < 0 < mid[:, 1, 0].mean()  # person 0 on the left
    # a window given right-to-left comes out left-to-right, identical to the ordered one
    assert np.allclose(normalise_pair(w[0][:, ::-1]), normalise_pair(w[0]), atol=1e-4)
    assert np.allclose(n[..., 2], w[0][..., 2])  # confidence kept


def test_normalise_pair_is_invariant_to_shift_and_scale_and_zeroes_missing():
    w = _pair_window(seed=1)[0]
    moved = w.copy()
    moved[..., :2] = moved[..., :2] * 1.7 + 123.0
    assert np.allclose(normalise_pair(w), normalise_pair(moved), atol=1e-4)
    w[:, 1, 0, 2] = 0.0  # person 1 loses the head
    n = normalise_pair(w)
    assert np.all(n[:, 1, 0, :2] == 0.0) and np.isfinite(n).all()
    assert np.isfinite(normalise_pair(np.zeros((T, 2, 9, 3), np.float32))).all()  # nothing detected


def test_normalise_batch_matches_single_and_mirror_swaps_people():
    w = _pair_window(n=3, seed=2)
    nb = normalise_pair_batch(torch.from_numpy(w)).numpy()
    assert np.allclose(nb[1], normalise_pair(w[1]), atol=1e-5)
    m = mirror_pairs(torch.from_numpy(nb)).numpy()
    assert np.allclose(m[:, :, 0, 0, 0], -nb[:, :, 1, 0, 0])  # the head of the new left person is the mirrored old right one
    assert np.allclose(m[:, :, 0, 1, 0], -nb[:, :, 1, 2, 0])  # left shoulder <-> right shoulder
    assert np.allclose(mirror_pairs(torch.from_numpy(m)).numpy(), nb, atol=1e-6)


# --------------------------------------------------------------------------- windows and labels
def test_pair_windows_need_both_seats_occupied():
    frames = 60
    kp = np.zeros((2, frames, 9, 3), np.float32)
    kp[..., 2] = 0.9
    state = np.full((2, frames), 2, np.int8)
    state[1, 26:] = 1  # seat B empty from frame 26: only the window at frame 0 has it >= 80% occupied
    room = {"room": "classroom-09", "codes": ["A", "B"], "kp": kp, "head": np.zeros((2, frames, 2), np.float32), "state": state,
            "t_ms": np.arange(frames) * 100.0, "polygons": {"A": _box(200, 300), "B": _box(400, 300)}}
    w = pair_windows(room)
    assert w["X"].shape[1:] == (WINDOW, 2, 9, 3)
    assert len(w["X"]) == 1 and w["t_start_ms"][0] == 0.0 and (w["seat_a"][0], w["seat_b"][0]) == ("A", "B")


def test_pair_windows_empty_frames_get_zero_confidence():
    frames = 40
    kp = np.ones((2, frames, 9, 3), np.float32)
    state = np.full((2, frames), 2, np.int8)
    state[0, :4] = 1  # 4 of 30 frames empty: still >= 80% occupied
    room = {"room": "classroom-09", "codes": ["A", "B"], "kp": kp, "head": np.zeros((2, frames, 2), np.float32), "state": state,
            "t_ms": np.arange(frames) * 100.0, "polygons": {"A": _box(200, 300), "B": _box(400, 300)}}
    w = pair_windows(room)
    assert len(w["X"]) > 0
    assert (w["X"][0, :4, 0, :, 2] == 0).all() and (w["X"][0, 4:, 0, :, 2] == 1).all()


EPISODES = [
    {"room": "classroom-03", "seat_code": "SEAT-CLASSROOM-03-01", "start_s": 10.0, "end_s": 20.0, "label": "SUSPICIOUS"},
    {"room": "classroom-03", "seat_code": "SEAT-CLASSROOM-03-02", "start_s": 40.0, "end_s": 50.0, "label": "UNSURE"},
    {"room": "classroom-03", "seat_code": "SEAT-CLASSROOM-03-02", "start_s": 60.0, "end_s": 70.0, "label": "NORMAL"},
]


def _label(t0: float, seat_a: str = "SEAT-CLASSROOM-03-01", seat_b: str = "SEAT-CLASSROOM-03-02") -> int:
    room = np.array(["classroom-03"])
    return int(label_pair_windows(room, np.array([seat_a]), np.array([seat_b]), np.array([t0 * 1000.0]), np.array([(t0 + 2.9) * 1000.0]), EPISODES)[0])


def test_label_rules():
    assert _label(12.0) == POSITIVE  # inside a SUSPICIOUS episode of seat a
    assert _label(0.0) == NEGATIVE
    assert _label(19.0) == IGNORE  # touches the episode by less than half
    assert _label(41.0) == IGNORE  # UNSURE episode of seat b
    assert _label(61.0) == NEGATIVE  # a NORMAL episode is no reason to leave a window out
    # either seat of the pair decides: the episode belongs to seat 01, the pair is (02, 01) here
    assert _label(12.0, "SEAT-CLASSROOM-03-02", "SEAT-CLASSROOM-03-01") == POSITIVE
    assert _label(12.0, "SEAT-CLASSROOM-03-05", "SEAT-CLASSROOM-03-06") == NEGATIVE  # other pair


def test_episode_recall_counts_detected_episodes():
    eps = [{"id": "e1", "room": "classroom-03", "seat_code": "S1", "start_s": 0, "end_s": 20, "label": "SUSPICIOUS"},
           {"id": "e2", "room": "classroom-03", "seat_code": "S2", "start_s": 0, "end_s": 20, "label": "SUSPICIOUS"},
           {"id": "e3", "room": "classroom-03", "seat_code": "S9", "start_s": 0, "end_s": 20, "label": "SUSPICIOUS"}]
    a, b = np.array(["S1", "S1", "S2", "S2"]), np.array(["S0", "S0", "S3", "S3"])
    t0 = np.array([0.0, 5000.0, 0.0, 5000.0])
    r = episode_recall(eps, "classroom-03", a, b, t0, t0 + 2900, np.array([0.1, 0.9, 0.2, 0.3]), 0.5)
    assert (r["episodes"], r["evaluable"], r["detected"]) == (3, 2, 1) and r["recall"] == 0.5  # S9 has no window


# --------------------------------------------------------------------------- synthetic leans
def _negatives(n: int = 40, seed: int = 0) -> np.ndarray:
    return np.stack([normalise_pair(w) for w in _pair_window(gap_px=300.0, n=n, seed=seed)])


def test_lean_moves_the_leaning_head_towards_the_partner_and_keeps_shapes():
    x = _negatives()
    rng = np.random.default_rng(0)
    y, info = lean_pairs(x, rng)
    assert y.shape == x.shape and y.dtype == np.float32 and np.isfinite(y).all()
    assert np.allclose(y[..., 2], x[..., 2])  # confidences untouched
    g0, g1 = head_gap(x), head_gap(y)
    assert np.nanmean(g1[:, -10:]) < np.nanmean(g0[:, -10:])  # heads end closer
    closer = np.nanmean(g1, axis=1) < np.nanmean(g0, axis=1)
    assert closer.mean() > 0.9
    assert info["leaner"].any(1).all() and info["profile"].shape == (len(x), T, 2) and (info["profile"] <= 1.0 + 1e-6).all()


def test_lean_away_moves_heads_apart_and_missing_joints_stay_missing():
    x = _negatives(30, 1)
    x[:, :, 1, 5, 2] = 0.0  # person 1's left wrist missing
    x[:, :, 1, 5, :2] = 0.0
    y, _ = lean_pairs(x, np.random.default_rng(1), away=True)
    assert np.nanmean(head_gap(y)[:, -10:]) > np.nanmean(head_gap(x)[:, -10:])
    assert np.all(y[:, :, 1, 5, :2] == 0.0)


def test_lean_is_reproducible_and_survives_missing_heads():
    x = _negatives(8, 2)
    x[:3, :, :, 0, 2] = 0.0
    x[:3, :, :, 0, :2] = 0.0
    a, _ = lean_pairs(x, np.random.default_rng(5))
    b, _ = lean_pairs(x, np.random.default_rng(5))
    assert np.array_equal(a, b) and np.isfinite(a).all()


# --------------------------------------------------------------------------- models
@pytest.mark.parametrize("arch,cls", [("gru", PairGRU), ("gcn", PairGCN)])
def test_model_shapes_and_size(arch, cls):
    x = torch.from_numpy(_negatives(5))
    m = build_pair_model(arch)
    assert isinstance(m, cls)
    assert m(x).shape == (5,) and torch.isfinite(m(x)).all()
    assert count_parameters(m) < 500_000


def test_features_and_adjacency_shapes_and_missing_safety():
    x = torch.from_numpy(_negatives(3))
    x[0, :, 1, :, 2] = 0.0
    x[0, :, 1, :, :2] = 0.0  # a whole person missing
    f = pair_features(x)
    assert f.shape == (3, T, NUM_PAIR_FEATURES) and torch.isfinite(f).all()
    a = pair_adjacency()
    assert a.shape == (18, 18) and np.allclose(a, a.T) and a[0, 9] > 0  # head-head cross edge


def test_augment_keeps_shape_and_training_runs_and_checkpoint_roundtrips(tmp_path):
    x = torch.from_numpy(_negatives(16))
    assert augment_pairs(x).shape == x.shape
    model, info = train_pair("gru", _negatives(60), steps=6, batch=16, device="cpu", log=lambda s: None)
    assert info["config"]["params"] == count_parameters(model)
    save_pair_checkpoint(model, dict(info["config"], threshold=0.4), tmp_path / "p.pt")
    loaded, cfg = load_pair_model(tmp_path / "p.pt")
    assert cfg["threshold"] == 0.4 and torch.allclose(loaded(x), model.eval()(x), atol=1e-5)


def test_pr_auc_perfect_and_random():
    assert pr_auc(np.array([0.9, 0.8]), np.array([0.1, 0.2])) == pytest.approx(1.0)
    assert 0.0 < pr_auc(np.array([0.5, 0.1]), np.array([0.5, 0.1])) < 1.0


# --------------------------------------------------------------------------- scorer
def test_scorer_scores_occupied_pairs_every_stride(tmp_path):
    model, info = train_pair("gru", _negatives(40), steps=4, batch=16, device="cpu", log=lambda s: None)
    save_pair_checkpoint(model, dict(info["config"], threshold=0.5), tmp_path / "p.pt")
    pairs = [("L0", "R0"), ("L1", "R1"), ("L2", "R2")]
    sc = PairScorer(pairs, tmp_path / "p.pt", device="cpu", stride=5)
    rng = np.random.default_rng(0)
    base = {s: np.concatenate([rng.uniform(100, 900, (17, 2)), np.full((17, 1), 0.9)], axis=1).astype(np.float32) for p in pairs for s in p}
    results = []
    for i in range(WINDOW + 5):
        frame = {s: (kp + np.array([rng.normal(0, 1), rng.normal(0, 1), 0], np.float32) if not (s == "R2" and i > 0) else None) for s, kp in base.items()}
        r = sc.update(frame)
        if r is not None:
            results.append((i, r))
    assert results and all((i + 1) % 5 == 0 for i, _ in results)
    assert all(r == {} for i, r in results if i + 1 < WINDOW)  # nothing is scored before a full window
    last = results[-1][1]
    assert set(last) == {("L0", "R0"), ("L1", "R1")}  # the pair whose seat is empty is not scored
    assert all(0.0 <= p <= 1.0 for p in last.values())
    out = sc.run_batch(np.zeros((4, WINDOW, 2, 9, 3), np.float32))
    assert out.shape == (4,) and np.isfinite(out).all()


# --------------------------------------------------------------------------- sustained monitor and pipeline hook
from classroom_monitor.behavior_model.pair_monitor import PairLeanMonitor, checkpoint_available  # noqa: E402


class _FakeScorer:
    """Stands in for ``PairScorer``: returns the scripted score of the pair every call."""

    threshold = 0.9

    def __init__(self, scores):
        self.scores, self.i = scores, 0

    def reset(self, seat=None):
        self.i = 0

    def update(self, frame):
        s = self.scores[min(self.i, len(self.scores) - 1)]
        self.i += 1
        return {("A", "B"): s} if s is not None else {}


def _run(monitor: PairLeanMonitor, n: int, rule_pairs_at=()):
    out = []
    for i in range(n):
        out.append((i * 100.0, monitor.update({}, i * 100.0, [("A", "B")] if i in rule_pairs_at else ())))
    return out


def test_monitor_needs_sustained_scores_then_emits_for_both_seats_with_hysteresis():
    scores = [0.95] * 4 + [0.2] * 3 + [0.95] * 12 + [0.85] * 3 + [0.2] * 3  # a short burst, a gap, a sustained lean, a dip above the release level
    m = PairLeanMonitor([("A", "B")], scorer=_FakeScorer(scores), sustain_windows=6, repeat_ms=1500.0)
    out = _run(m, len(scores))
    emitted = [(t, p) for t, p in out if p]
    assert emitted and emitted[0][0] >= (4 + 3 + 6 - 1) * 100.0  # not for the 4-window burst
    first = emitted[0][1]
    assert {p.seat_id for p in first} == {"A", "B"} and {p.target_neighbor_id for p in first} == {"A", "B"}
    assert all(p.pattern_type == "HEADS_TOGETHER" and p.metadata["source"] == "pair_model" for p in first)
    assert all(b[0] - a[0] >= 1500.0 for a, b in zip(emitted, emitted[1:]))  # repeat interval
    assert not m.states[("A", "B")].active  # released at the end


def test_monitor_stays_quiet_where_the_rules_raised_the_pair():
    m = PairLeanMonitor([("A", "B")], scorer=_FakeScorer([0.95] * 20), sustain_windows=3, repeat_ms=500.0)
    out = _run(m, 20, rule_pairs_at=range(0, 20, 5))
    assert not any(p for _, p in out)


def test_monitor_samples_at_ten_hertz_whatever_the_frame_rate():
    m = PairLeanMonitor([("A", "B")], scorer=_FakeScorer([0.0]), sustain_windows=3)
    for i in range(90):  # 30 fps for 3 s
        m.update({}, i * 33.3)
    assert m.scorer.i == 30


def test_pipeline_without_checkpoint_is_a_no_op(tmp_path):
    from classroom_monitor.pipeline.srs_v2_pipeline import SRSv2Pipeline

    pipe = SRSv2Pipeline.__new__(SRSv2Pipeline)
    pipe.pair_config = {"checkpoint": str(tmp_path / "missing.pt")}
    pipe.pair_monitor, pipe._pair_resolved = None, False
    assert not checkpoint_available(tmp_path / "missing.pt")
    assert pipe._pair_patterns(np.zeros((10, 10, 3), np.uint8), 0.0, []) == []
    assert pipe._pair_resolved and pipe.pair_monitor is None
    pipe2 = SRSv2Pipeline.__new__(SRSv2Pipeline)
    pipe2.pair_config, pipe2.pair_monitor, pipe2._pair_resolved = {"enabled": False}, None, False
    assert pipe2._pair_patterns(np.zeros((10, 10, 3), np.uint8), 0.0, []) == []


def _kp(x: float) -> np.ndarray:
    return np.concatenate([np.full((17, 1), x, np.float32), np.zeros((17, 1), np.float32), np.full((17, 1), 0.9, np.float32)], axis=1)


def test_monitor_regularises_dropped_frames_to_a_ten_hertz_grid():
    """A LIVE run skips frames (gaps of 33 ms - 1 s): the scorer still sees 10 frames per second of video."""
    rng = np.random.default_rng(0)
    m = PairLeanMonitor([("A", "B")], scorer=_FakeScorer([0.0]), sustain_windows=3)
    t, seen = 0.0, []
    while t < 20000:
        m.update({"A": _kp(t / 100.0), "B": None}, t)
        t += float(rng.choice([33.3, 66.7, 100.0, 300.0, 1000.0]))
    assert abs(m.scorer.i - 200) <= 12  # 20 s at 10 Hz (the last gap may end the video short)


def test_monitor_interpolates_between_analysed_frames_and_restarts_after_a_long_gap():
    seen = []

    class Spy(_FakeScorer):
        def update(self, frame):
            seen.append(None if frame.get("A") is None else float(frame["A"][0, 0]))
            return super().update(frame)

        def reset(self, seat=None):
            seen.append("reset")

    m = PairLeanMonitor([("A", "B")], scorer=Spy([0.0]), sustain_windows=3)
    m.update({"A": _kp(0.0)}, 0.0)
    m.update({"A": _kp(10.0)}, 500.0)  # one skipped half second
    assert seen[:6] == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]  # linear, on the 100 ms grid
    m.update({"A": _kp(10.0)}, 9000.0)  # the camera was away
    assert seen[-2:] == ["reset", 10.0]
    assert m.update({"A": _kp(10.0)}, 9000.0) == []  # a repeated timestamp is ignored


def test_monitor_sustained_lean_survives_irregular_frames():
    m = PairLeanMonitor([("A", "B")], scorer=_FakeScorer([0.95] * 400), sustain_windows=6)
    rng = np.random.default_rng(1)
    t, got = 0.0, []
    while t < 12000:
        got += m.update({"A": _kp(0.0)}, t)
        t += float(rng.choice([33.3, 100.0, 400.0, 1000.0]))
    assert got and got[0].end_timestamp_ms == pytest.approx(500.0)  # 6 grid windows (the fake scorer scores every tick) after the start, whatever frames came


def test_monitor_waits_through_short_gaps_without_scores_but_not_long_ones():
    gap = [None] * 20  # 2 s without a window
    m = PairLeanMonitor([("A", "B")], scorer=_FakeScorer([0.95] * 3 + gap + [0.95] * 3), sustain_windows=6, missing_tolerance_ms=5000.0)
    assert any(p for _, p in _run(m, 26))  # 3 + 3 windows, the gap does not reset the run
    m = PairLeanMonitor([("A", "B")], scorer=_FakeScorer([0.95] * 3 + [None] * 80 + [0.95] * 3), sustain_windows=6, missing_tolerance_ms=5000.0)
    assert not any(p for _, p in _run(m, 86))  # 8 s without a window: start over
