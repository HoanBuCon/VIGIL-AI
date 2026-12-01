"""Fine-tuning of the behaviour model on real windows: labelling, the extra class, head input, metrics and the scorer (CPU)."""

import numpy as np
import pytest
import torch

from classroom_monitor.behavior_model.finetune import (LEAN, finetune, recall_at_far, roc_auc, sampling_class_weights, save_checkpoint,
                                                       target_classes)
from classroom_monitor.behavior_model.model import (HEAD_FEATURES, NUM_FEATURES, SkeletonGCN, build_features, expand_state, head_channels,
                                                    load_model)
from classroom_monitor.behavior_model.real_labels import IGNORE, NORMAL, PAIRS, SUSPICIOUS, label_windows, pair_index, seat_number
from classroom_monitor.behavior_model.scorer import BehaviourScorer, normalise_batch
from classroom_monitor.behavior_model.skeleton import GROUPS, LEGACY_GROUPS, NTU_GROUP, WINDOW
from classroom_monitor.behavior_model.train import normalise_all
from classroom_monitor.behavior_model.view import normalise

T, V = 30, 9
BASE = np.array([[0, -60], [-40, 0], [40, 0], [-60, 60], [60, 60], [-50, 110], [50, 110], [-30, 120], [30, 120]], np.float32)


def _windows(n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xy = BASE + rng.normal(0, 2, size=(n, T, V, 2)) + 500
    return np.concatenate([xy, rng.uniform(0.5, 1.0, size=(n, T, V, 1))], axis=-1).astype(np.float32)


def _legacy_checkpoint(path, num_classes: int = 6) -> None:
    """A checkpoint in the format of the NTU-only model: six classes, no ``with_head`` key."""
    model = SkeletonGCN(num_classes=num_classes)
    torch.save({"state_dict": model.state_dict(), "config": {"arch": "gcn", "groups": list(GROUPS[:num_classes])}, "feature_version": "v1"}, path)


# --------------------------------------------------------------------------- labelling
EPISODES = [
    {"room": "classroom-03", "seat_code": "SEAT-CLASSROOM-03-01", "start_s": 10.0, "end_s": 20.0, "label": "SUSPICIOUS"},
    {"room": "classroom-03", "seat_code": "SEAT-CLASSROOM-03-01", "start_s": 19.0, "end_s": 30.0, "label": "SUSPICIOUS"},
    {"room": "classroom-03", "seat_code": "SEAT-CLASSROOM-03-02", "start_s": 40.0, "end_s": 50.0, "label": "UNSURE"},
    {"room": "classroom-03", "seat_code": "SEAT-CLASSROOM-03-03", "start_s": 0.0, "end_s": 5.0, "label": "NORMAL"},
]


def _label(room, seat, t0_s, t1_s):
    return label_windows(np.array([room]), np.array([seat]), np.array([t0_s * 1000.0]), np.array([t1_s * 1000.0]), EPISODES)[0]


def test_window_label_rules():
    s1, s2 = "SEAT-CLASSROOM-03-01", "SEAT-CLASSROOM-03-02"
    r = "classroom-03"
    assert _label(r, s1, 12, 15) == SUSPICIOUS  # fully inside
    assert _label(r, s1, 8.5, 11.5) == SUSPICIOUS  # 1.5 of 3 s inside = exactly 50%
    assert _label(r, s1, 8.4, 11.4) == IGNORE  # 1.6 s outside: only 47% inside
    assert _label(r, s1, 18, 21) == SUSPICIOUS  # the two overlapping episodes are merged, not double counted
    assert _label(r, s1, 30.5, 33.5) == NORMAL  # no overlap
    assert _label(r, s1, 29, 32) == IGNORE  # 1 s of 3 inside
    assert _label(r, s2, 12, 15) == NORMAL  # SUSPICIOUS episode of another seat
    assert _label(r, s2, 38.5, 41.5) == IGNORE  # touches an UNSURE episode
    assert _label(r, s2, 42, 45) == IGNORE
    assert _label(r, "SEAT-CLASSROOM-03-03", 1, 4) == NORMAL  # a NORMAL episode changes nothing
    assert _label("classroom-01", s1, 12, 15) == NORMAL  # same seat code, other room


def test_target_classes_and_pairs():
    y = target_classes(np.array([NORMAL, SUSPICIOUS, IGNORE], dtype=np.int8))
    assert list(y) == [GROUPS.index("NORMAL"), LEAN, -1]
    assert seat_number("SEAT-CLASSROOM-03-07") == 7
    room = np.array(["classroom-03", "classroom-03", "classroom-03", "classroom-01"])
    seat = np.array(["SEAT-CLASSROOM-03-06", "SEAT-CLASSROOM-03-07", "SEAT-CLASSROOM-03-09", "SEAT-CLASSROOM-01-01"])
    assert list(pair_index(room, seat)) == [PAIRS.index((5, 6)), -1, PAIRS.index((9, 10)), -1]


# --------------------------------------------------------------------------- the extra class
def test_extra_class_is_appended_without_shifting_indices():
    assert GROUPS[:6] == LEGACY_GROUPS == ("NORMAL", "DEVICE", "REACH_HIDDEN", "PAPER", "SIGNAL", "FACE_EAR")
    assert GROUPS[-1] == "NEIGHBOUR_LEAN" and len(GROUPS) == 7
    assert "NEIGHBOUR_LEAN" not in NTU_GROUP.values()  # no NTU action stands for it


def test_old_checkpoint_loads_and_expands(tmp_path):
    _legacy_checkpoint(tmp_path / "old.pt")
    model, cfg = load_model(tmp_path / "old.pt")
    assert model.head.out_features == 6 and cfg["with_head"] is False
    x = build_features(torch.from_numpy(normalise_all(_windows(3))))
    old_logits = model(x)
    assert old_logits.shape == (3, 6)

    ck = torch.load(tmp_path / "old.pt", weights_only=False)
    for with_head in (False, True):
        new = SkeletonGCN(num_classes=len(GROUPS), in_channels=NUM_FEATURES + (HEAD_FEATURES if with_head else 0))
        new.load_state_dict(expand_state(ck["state_dict"], new))
        new.eval()
        assert torch.equal(new.head.weight[:6], ck["state_dict"]["head.weight"])
        feats = build_features(torch.from_numpy(normalise_all(_windows(3))), None, with_head)
        logits = new(feats)
        assert logits.shape == (3, 7)
        if not with_head:  # same input, same old logits (the new class only adds a column)
            assert torch.allclose(logits[:, :6], old_logits, atol=1e-5)


# --------------------------------------------------------------------------- head channels
def test_head_channels_are_nan_safe():
    x = torch.from_numpy(normalise_all(_windows(2)))
    head = torch.full((2, T, 2), float("nan"))
    head[0, 5] = torch.tensor([45.0, -30.0])
    head[0, 6] = torch.tensor([float("inf"), 0.0])
    head[1, :, 0] = 20.0  # yaw only, pitch NaN: the sample is incomplete
    ch = head_channels(head, x)
    assert ch.shape == (2, HEAD_FEATURES, T, V) and torch.isfinite(ch).all()
    assert torch.allclose(ch[0, :3, 5, 0], torch.tensor([0.5, -0.5, 1.0]))
    assert ch[0, 2].sum() == 1 and (ch[1] == 0).all() and (ch[:, :, :, 1:] == 0).all()
    assert (head_channels(None, x) == 0).all()
    f = build_features(x, head, with_head=True)
    assert f.shape == (2, NUM_FEATURES + HEAD_FEATURES, T, V) and torch.isfinite(f).all()
    assert torch.equal(f[:, :NUM_FEATURES], build_features(x))  # the first seven channels do not change


# --------------------------------------------------------------------------- metrics
def test_auc_and_recall_at_far():
    assert roc_auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert roc_auc(np.array([1.0]), np.array([1.0])) == 0.5  # ties count half
    assert roc_auc(np.array([1.0, 2.0]), np.array([1.5])) == 0.5
    neg = np.arange(100, dtype=float)  # 2% false alarms: at most 2 negatives above the threshold
    pos = np.array([50.0, 97.5, 98.5, 150.0])
    rec, thr = recall_at_far(pos, neg, 0.02)
    assert thr == 97.0 and rec == 0.75 and (neg > thr).sum() == 2
    assert np.isnan(roc_auc(np.zeros(0), neg))


def test_sampling_class_weights_cover_present_classes_only():
    w = sampling_class_weights(np.array([0] * 90 + [1] * 10), np.array([0, 0, 0]), 128, 96, 0.35)
    assert w[2:].eq(0).all() and w[0] > 0 and w[1] > 0  # no positive in the real set: LEAN gets no weight
    w = sampling_class_weights(np.array([0] * 90 + [1] * 10), np.array([0, LEAN]), 128, 96, 0.35)
    assert w[LEAN] > 0


# --------------------------------------------------------------------------- tiny fine-tune
@pytest.mark.parametrize("with_head", [False, True])
def test_finetune_tiny_run(tmp_path, with_head):
    _legacy_checkpoint(tmp_path / "ntu.pt")
    rng = np.random.default_rng(1)
    sx, sy = normalise_all(_windows(40, 1)), rng.integers(0, 6, 40)
    rx = normalise_all(_windows(20, 2))
    rh = rng.uniform(-60, 60, size=(20, T, 2)).astype(np.float32)
    rh[::3] = np.nan
    ry = np.array([0] * 10 + [LEAN] * 6 + [-1] * 4)  # -1 (IGNORE) rows are dropped
    model, info = finetune(sx, sy, rx, rh, ry, tmp_path / "ntu.pt", with_head=with_head, epochs=1, steps_per_epoch=2, synth_batch=8,
                           real_batch=8, device="cpu", log=lambda s: None)
    assert model.head.out_features == len(GROUPS)
    assert info["config"]["real_windows"] == {"normal": 10, "neighbour_lean": 6}
    assert all(torch.isfinite(p).all() for p in model.parameters())
    save_checkpoint(model, info["config"], tmp_path / "ft.pt")
    again, cfg = load_model(tmp_path / "ft.pt")
    assert cfg["with_head"] is with_head and tuple(cfg["groups"]) == GROUPS
    x = build_features(torch.from_numpy(rx[:2]), torch.from_numpy(rh[:2]), with_head)
    assert torch.allclose(again(x), model.eval()(x), atol=1e-5)


# --------------------------------------------------------------------------- scorer
def test_normalise_batch_matches_view_normalise():
    w = _windows(6, 3)
    w[0, :, 1, 2] = 0.0  # left shoulder never seen: fallback path
    w[1] = 0.0  # nothing present
    w[2, ::2, 2, 2] = 0.0  # right shoulder on half the frames
    w[3, :, 5, 2] = 0.1  # a wrist below the confidence floor
    got = normalise_batch(torch.from_numpy(w)).numpy()
    want = np.stack([normalise(x) for x in w])
    assert np.allclose(got, want, atol=1e-5)


def _coco_frame(rng, shift: float = 0.0) -> np.ndarray:
    kp = np.zeros((17, 3), np.float32)
    kp[:, 2] = 0.9
    kp[0:5, :2] = [500 + shift, 440]  # face
    for j, (x, y) in {5: (460, 500), 6: (540, 500), 7: (440, 560), 8: (560, 560), 9: (450, 620), 10: (550, 620),
                      11: (470, 620), 12: (530, 620)}.items():
        kp[j, :2] = (x + shift, y)
    kp[:, :2] += rng.normal(0, 1.0, size=(17, 2))
    return kp


@pytest.mark.parametrize("with_head", [False, True])
def test_scorer_buffer_and_batch_shapes(tmp_path, with_head):
    _legacy_checkpoint(tmp_path / "ntu.pt")
    sx = normalise_all(_windows(16, 1))
    model, info = finetune(sx, np.zeros(16, np.int64), sx, np.full((16, T, 2), np.nan, np.float32), np.array([0] * 8 + [LEAN] * 8),
                           tmp_path / "ntu.pt", with_head=with_head, epochs=1, steps_per_epoch=1, synth_batch=4, real_batch=4,
                           device="cpu", log=lambda s: None)
    save_checkpoint(model, info["config"], tmp_path / "m.pt")
    scorer = BehaviourScorer(tmp_path / "m.pt", device="cpu", stride=5)
    assert scorer.groups == GROUPS and scorer.with_head is with_head
    rng = np.random.default_rng(0)
    results = []
    for f in range(WINDOW + 10):
        frame = {"A": (_coco_frame(rng), (10.0, -5.0)), "B": (_coco_frame(rng, 200), None), "C": (None, None)}
        if f >= 20:
            frame["D"] = (_coco_frame(rng, 400), (0.0, 0.0))  # appears late
        out = scorer.update(frame)
        results.append(out)
        assert (out is not None) == ((f + 1) % 5 == 0)  # a result every stride frames
    assert all(r == {} for r in results[:WINDOW - 1] if r is not None)  # nothing before the first window is full
    last = results[-1]
    assert set(last) == {"A", "B"}  # C is empty, D has only 20 frames so far (full window needs 30)
    for p in last.values():
        assert p.shape == (len(GROUPS),) and np.isclose(p.sum(), 1.0, atol=1e-4)
    assert set(scorer.rings) == {"A", "B", "D"}  # C was never occupied: no buffer

    # a seat that leaves is no longer scored once more than 20% of its window is empty, and its buffer goes after a window
    for _ in range(8):
        out = scorer.update({"A": (_coco_frame(rng), None)})
    assert "B" not in scorer.score() and "A" in scorer.score()
    for _ in range(WINDOW):
        scorer.update({"A": (_coco_frame(rng), None)})
    assert "B" not in scorer.rings
    # the batch call alone
    probs = scorer.run_batch(np.stack([_windows(1)[0], _windows(1, 5)[0]]), np.full((2, T, 2), np.nan, np.float32))
    assert probs.shape == (2, len(GROUPS))
    scorer.reset("A")
    assert "A" not in scorer.rings


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_scorer_cuda_graph_matches_eager(tmp_path):
    _legacy_checkpoint(tmp_path / "ntu.pt")
    w = _windows(11, 4)
    graph = BehaviourScorer(tmp_path / "ntu.pt", device="cuda")
    eager = BehaviourScorer(tmp_path / "ntu.pt", device="cuda", use_graph=False)
    assert graph.groups == LEGACY_GROUPS  # a six-class NTU-only checkpoint still serves
    for n in (1, 11):  # batches are padded to a bucket; the padding must not change the real rows
        assert np.allclose(graph.run_batch(w[:n]), eager.run_batch(w[:n]), atol=1e-4)
