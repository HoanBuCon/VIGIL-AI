"""NTU source of the behaviour model: canonical body frame, resampling, filtering, cache."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np

from classroom_monitor.behavior_model.ntu_source import (
    build_from_ntu,
    canonical_axes,
    load_ntu_cache,
    pair_sequence,
    save_cache,
    single_sequence,
    to_body_frame,
)
from classroom_monitor.behavior_model.skeleton import GROUPS, JOINTS, KINECT

# A person as a right-handed *source* sees them (x = left, y = up, z = forward), metres, at a desk
BODY = {
    "head": (0.0, 0.25, 0.02),
    "l_shoulder": (0.2, 0.0, 0.0),
    "r_shoulder": (-0.2, 0.0, 0.0),
    "l_elbow": (0.25, -0.25, 0.1),
    "r_elbow": (-0.25, -0.25, 0.1),
    "l_wrist": (0.15, -0.3, 0.35),
    "r_wrist": (-0.15, -0.3, 0.35),
    "l_hip": (0.12, -0.5, 0.0),
    "r_hip": (-0.12, -0.5, 0.0),
}
POSE = np.array([BODY[n] for n in JOINTS], dtype=np.float32)


def _rot(ax: float, ay: float, az: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rx @ ry @ rz  # proper rotation, det = +1


def _kinect(seq9: np.ndarray, rot: np.ndarray, shift=(0.3, 1.0, 2.5)) -> np.ndarray:
    """Place ``[T, 9, 3]`` joints in a Kinect ``[T, 25, 3]`` array, rotated and moved."""
    out = np.zeros(seq9.shape[:-2] + (25, 3), dtype=np.float32)
    moved = seq9 @ rot.T + np.asarray(shift, dtype=np.float32)
    for j, name in enumerate(JOINTS):
        out[..., KINECT[name], :] = moved[..., j, :]
    return out


def _sway(t: int) -> np.ndarray:
    """``[t, 9, 3]``: the pose drifting 2 cm per frame along +x, so per-frame centring would hide it."""
    seq = np.repeat(POSE[None], t, axis=0)
    seq[:, :, 0] += 0.02 * np.arange(t)[:, None]
    return seq


def test_canonical_axes_face_minus_z_up_y_left_x() -> None:
    rot = _rot(0.7, -2.1, 0.4)
    seq = _kinect(np.repeat(POSE[None], 12, axis=0), rot)
    seq9 = np.stack([seq[:, KINECT[n]] for n in JOINTS], axis=1)
    origin, r = canonical_axes(seq9)
    out = to_body_frame(seq9, origin, r)
    expected = (POSE - POSE[[1, 2]].mean(axis=0)) * np.array([1, 1, -1], dtype=np.float32)  # origin = mid-shoulder, z = back
    np.testing.assert_allclose(out[0], expected, atol=1e-4)
    assert out[0, JOINTS.index("l_shoulder"), 0] > 0.0  # left on +X
    assert out[0, JOINTS.index("l_wrist"), 2] < 0.0  # hands in front: -Z
    assert out[0, JOINTS.index("head"), 1] > 0.0  # head above: +Y
    assert abs(np.linalg.det(r) + 1.0) < 1e-4  # (left, up, back) is left-handed by design


def test_body_sway_is_kept() -> None:
    seq = single_sequence(_kinect(_sway(60), _rot(0.1, 0.2, 0.3))[None])
    assert seq is not None
    spread = np.linalg.norm(seq[-1, 0] - seq[0, 0])
    assert abs(spread - 0.02 * 3 * (len(seq) - 1)) < 1e-3  # 3 source frames per kept frame


def test_resampling_and_zero_frames_dropped() -> None:
    kp = _kinect(_sway(90), np.eye(3))
    kp[3] = 0  # frame 3 is kept by the 1-in-3 step and is empty
    seq = single_sequence(kp[None])
    assert seq is not None and len(seq) == 29  # 30 frames at 10 fps minus the empty one


def test_main_body_is_chosen_among_persons() -> None:
    real = _kinect(_sway(60), np.eye(3))
    ghost = np.zeros_like(real)
    ghost[:10] = real[:10] + 1.0
    a = single_sequence(np.stack([ghost, real]))
    b = single_sequence(real[None])
    np.testing.assert_allclose(a, b)


def test_pair_uses_first_person_frame() -> None:
    p0 = _kinect(_sway(60), np.eye(3))
    p1 = _kinect(_sway(60), np.eye(3), shift=(0.3 + 0.8, 1.0, 2.5))  # 0.8 m to the first person's left
    out = pair_sequence(np.stack([p0, p1]))
    assert out is not None and out.shape[1:] == (2, 9, 3)
    # The neighbour is at +x (left) of the first person
    assert abs((out[0, 1, 0, 0] - out[0, 0, 0, 0]) - 0.8) < 1e-3
    assert pair_sequence(p0[None]) is None


def _fake_ntu() -> Dict:
    def ann(name: str, persons: int = 1, t: int = 60) -> Dict:
        kp = np.stack([_kinect(_sway(t), _rot(0.2, 1.0, 0.0))] * persons)
        return {"frame_dir": name, "label": int(name[-3:]) - 1, "keypoint": kp, "total_frames": t}

    anns = [
        ann("S001C001P001R001A012"),  # write: NORMAL
        ann("S002C001P007R001A028"),  # phone call: DEVICE
        ann("S002C001P008R001A050"),  # punch: not in any group
        ann("S003C002P005R001A117", persons=2),  # whisper: pair
        ann("S003C002P006R001A056", persons=1),  # pair action but a single body: unusable
    ]
    return {"split": {"xsub_train": ["S001C001P001R001A012"], "xsub_val": ["S002C001P007R001A028", "S003C002P005R001A117"]}, "annotations": anns}


def test_filter_split_and_groups() -> None:
    singles, pairs = build_from_ntu(_fake_ntu())
    assert len(singles) == 2 and len(pairs) == 1
    assert list(singles.a_number) == [12, 28]
    assert list(singles.group) == [GROUPS.index("NORMAL"), GROUPS.index("DEVICE")]
    assert list(singles.subject) == [1, 7]
    assert list(singles.is_train) == [True, False]
    assert list(pairs.a_number) == [117] and list(pairs.subject) == [5] and list(pairs.is_train) == [False]
    assert singles.sequence(0).shape == (20, 9, 3)


def test_cache_round_trip(tmp_path: Path) -> None:
    singles, pairs = build_from_ntu(_fake_ntu())
    save_cache(singles, tmp_path / "s.npz")
    save_cache(pairs, tmp_path / "p.npz")
    back = load_ntu_cache(tmp_path / "s.npz")
    assert len(back) == len(singles)
    assert back.frames.dtype == np.float32 and back.offsets.dtype == np.int64
    for i in range(len(back)):
        np.testing.assert_array_equal(back.sequence(i), singles.sequence(i))
    np.testing.assert_array_equal(back.is_train, singles.is_train)
    assert load_ntu_cache(tmp_path / "p.npz").frames.shape[1:] == (2, 9, 3)
