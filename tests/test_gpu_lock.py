"""GPU work of the Live pipeline runs under the process-wide GPU_LOCK (two rooms crashed CUDA without it)."""

import numpy as np
import pytest
import torch

import classroom_monitor.behavior_model.pair_scorer as pair_scorer
from classroom_monitor.detector import ModelUnavailableError, PoseClassroomDetector
from classroom_monitor.gpu_lock import GPU_LOCK


def _held() -> bool:
    return GPU_LOCK._is_owned()


def test_pose_forward_holds_gpu_lock():
    seen = []

    def model(*_a, **_k):
        seen.append(_held())
        raise RuntimeError("stop after the call")

    det = PoseClassroomDetector.__new__(PoseClassroomDetector)
    det.model, det._is_mock, det.half, det.confidence = model, False, False, 0.5
    det.config = type("C", (), {"pose_input_resolution": 640})()
    with pytest.raises(ModelUnavailableError):
        det.detect(np.zeros((8, 8, 3), np.uint8))
    assert seen == [True]
    assert not _held()


def test_pair_forward_holds_gpu_lock(monkeypatch):
    seen = []
    monkeypatch.setattr(pair_scorer, "normalise_pair_batch", lambda x: x)
    scorer = pair_scorer.PairScorer.__new__(pair_scorer.PairScorer)
    scorer.device = torch.device("cpu")
    scorer.model = lambda x: (seen.append(_held()), torch.zeros(len(x)))[1]
    out = scorer.run_batch(np.zeros((2, 3), np.float32))
    assert seen == [True] and out.shape == (2,)
    assert not _held()


def test_gpu_lock_is_reentrant():
    with GPU_LOCK:
        with GPU_LOCK:
            assert _held()
