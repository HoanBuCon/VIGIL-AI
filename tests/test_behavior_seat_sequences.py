"""Seat sequences of the behaviour model: COCO conversion and shapes, with a mocked detector."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np

from classroom_monitor.behavior_model.seat_sequences import STATE_CODES, build_pipeline, collect_sequences, sampling_step
from classroom_monitor.behavior_model.skeleton import JOINTS, NUM_JOINTS, coco_to_vigil
from classroom_monitor.demo.config import DemoVideoConfig
from classroom_monitor.head_pose_provider import HeadOrientationEstimate
from classroom_monitor.models import Detection
from classroom_monitor.seat_manager import SeatState

W, H = 640, 360


def _person(cx: float, top: float = 60.0) -> Detection:
    """A seated upper body centred on ``cx``; COCO-17 keypoints (x, y, conf)."""
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[0] = (cx, top, 0.9)
    kp[1] = (cx - 5, top - 4, 0.8)
    kp[2] = (cx + 5, top - 4, 0.6)
    kp[5] = (cx - 30, top + 40, 0.9)
    kp[6] = (cx + 30, top + 40, 0.9)
    kp[7] = (cx - 35, top + 80, 0.9)
    kp[8] = (cx + 35, top + 80, 0.9)
    kp[9] = (cx - 30, top + 110, 0.8)
    kp[10] = (cx + 30, top + 110, 0.1)
    kp[11] = (cx - 20, top + 130, 0.9)
    kp[12] = (cx + 20, top + 130, 0.9)
    return Detection(class_id=0, class_name="person", confidence=0.9,
                     bbox=(int(cx - 40), int(top - 10), int(cx + 40), int(top + 140)), keypoints=kp)


class FakeDetector:
    """Seat A has a student in every frame, seat B only in the first half."""

    capability_health: Dict[str, str] = {"pose": "REAL"}
    inference_mode = "FAKE"
    last_speed: Dict[str, float] = {}

    def ensure_available(self) -> None:
        pass

    def detect(self, frame: np.ndarray, frame_index: int = 0) -> List[Detection]:
        people = [_person(150.0)]
        if frame_index <= 30:
            people.append(_person(450.0))
        return people


class FakeHead:
    def estimate_batch(self, requests: List[Dict[str, Any]], frame: np.ndarray) -> Dict[str, HeadOrientationEstimate]:
        return {r["seat_id"]: HeadOrientationEstimate(yaw=12.0, pitch=-4.0, quality=0.9, source="fake") for r in requests}

    def get_telemetry(self) -> Dict[str, Any]:
        return {}


def _config() -> DemoVideoConfig:
    seats = [
        {"seat_code": "A", "polygon_json": [[60, 40], [260, 40], [260, 260], [60, 260]]},
        {"seat_code": "B", "polygon_json": [[360, 40], [560, 40], [560, 260], [360, 260]]},
    ]
    return DemoVideoConfig(name="synthetic", video_path=Path("synthetic.mp4"), room_code="ROOM-T", camera_id="CAM-T",
                           seats_preset=seats, save_evidence=False, allow_mock=True)


def test_coco_to_vigil_maps_joints_and_averages_face():
    kp = np.zeros((17, 3), dtype=np.float32)
    kp[0] = (100, 50, 1.0)   # nose
    kp[1] = (110, 50, 1.0)   # left eye
    kp[9] = (7, 8, 0.5)      # left wrist
    out = coco_to_vigil(kp)
    assert out.shape == (NUM_JOINTS, 3) and out.dtype == np.float32
    assert np.allclose(out[0], (105, 50, 1.0))                 # confidence-weighted face mean
    assert np.allclose(out[JOINTS.index("l_wrist")], (7, 8, 0.5))
    assert out[JOINTS.index("r_hip"), 2] == 0                  # missing stays conf 0
    assert coco_to_vigil(np.zeros((4, 17, 3))).shape == (4, NUM_JOINTS, 3)  # batched


def test_sampling_step_follows_the_real_fps():
    assert sampling_step(30.0) == 3
    assert sampling_step(25.0) == 2
    assert sampling_step(10.0) == 1


def test_sequence_shapes_and_contract():
    pipeline, _seating = build_pipeline(_config(), detector=FakeDetector(), head_provider=FakeHead())
    frame = np.zeros((H, W, 3), dtype=np.uint8)
    step = 3
    frames = [(i, frame) for i in range(step, 150 + 1, step)]  # 50 analysed frames of a 30 fps video
    seq = collect_sequences(frames, pipeline, source_fps=30.0, step=step)

    assert seq.seat_codes == ["A", "B"]
    t = len(frames)
    assert seq.keypoints.shape == (2, t, NUM_JOINTS, 3) and seq.keypoints.dtype == np.float32
    assert seq.head.shape == (2, t, 2) and seq.head.dtype == np.float32
    assert seq.state.shape == (2, t)
    assert seq.t_ms.shape == (t,) and seq.t_ms.dtype == np.float64
    assert np.allclose(np.diff(seq.t_ms), 100.0)
    assert seq.frame_size == (W, H)
    assert set(seq.polygons) == {"A", "B"} and seq.sample_fps == 10.0
    assert seq.seat("A")["keypoints"].shape == (t, NUM_JOINTS, 3)

    a = seq.seat("A")
    assert (a["state"] == STATE_CODES[SeatState.OCCUPIED]).all()
    assert (a["keypoints"][:, 0, 2] > 0).all()
    # Seat B's student leaves after frame 30: no skeleton afterwards, and no stale head sample
    late = seq.t_ms > 31 * 1000.0 / 30.0 + 1.0
    assert late.any()
    assert (seq.keypoints[1, late, :, 2] == 0).all()
    assert np.isnan(seq.head[1, late]).all()
    # Head pose: the production yaw baseline needs ~2 s of samples first (NaN), then yaw is
    # relative to the student's own neutral (a constant 12 deg head is 0 deg) and pitch is kept
    assert np.isnan(seq.head[0, :3, 0]).all()
    assert np.allclose(seq.head[0, -1], (0.0, -4.0), atol=1e-3)
    assert (~np.isnan(seq.head[0, :, 0])).mean() > 0.5
