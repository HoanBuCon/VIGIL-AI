"""The joint set, the behaviour groups and the conversions shared by every data source.

COCO-17 (YOLO-Pose) has a face (nose, eyes, ears) but no head joint; the Kinect skeleton
of NTU has a head joint but no face.  Both are reduced to one ``head`` point: the
confidence-weighted mean of the visible face keypoints for COCO, the Head joint for NTU.
Left and right are the person's own on both.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

FPS = 10
WINDOW = 30  # 3 s
STRIDE = 5  # a window every 0.5 s

JOINTS: Tuple[str, ...] = (
    "head",
    "l_shoulder",
    "r_shoulder",
    "l_elbow",
    "r_elbow",
    "l_wrist",
    "r_wrist",
    "l_hip",
    "r_hip",
)
NUM_JOINTS = len(JOINTS)
# Bones of the graph used by the model (child, parent)
BONES: Tuple[Tuple[int, int], ...] = ((0, 1), (0, 2), (1, 2), (3, 1), (4, 2), (5, 3), (6, 4), (7, 1), (8, 2), (7, 8))

COCO_FACE = (0, 1, 2, 3, 4)  # nose, eyes, ears
COCO_BODY = {"l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8, "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12}

# Kinect v2 joint indices (NTU RGB+D, 25 joints)
KINECT = {"head": 3, "l_shoulder": 4, "r_shoulder": 8, "l_elbow": 5, "r_elbow": 9, "l_wrist": 6, "r_wrist": 10, "l_hip": 12, "r_hip": 16}

# Behaviour groups and the NTU-120 actions (1-based A-numbers) that stand for them.
# Finger signs cannot be told apart without hand keypoints, so they form one group.
# New groups are only ever appended, so the indices of an older checkpoint stay valid
# (``LEGACY_GROUPS`` are the six of the NTU-only model).  NEIGHBOUR_LEAN (leaning towards a
# desk-mate, heads together over one paper) has no NTU action: it comes from real windows only.
GROUPS: Tuple[str, ...] = ("NORMAL", "DEVICE", "REACH_HIDDEN", "PAPER", "SIGNAL", "FACE_EAR", "NEIGHBOUR_LEAN")
LEGACY_GROUPS: Tuple[str, ...] = GROUPS[:6]
NTU_GROUP: Dict[int, str] = {
    **{a: "NORMAL" for a in (1, 11, 12, 34, 35, 36, 37, 39, 40, 68, 79, 96)},
    **{a: "DEVICE" for a in (28, 29, 30, 32, 33)},
    **{a: "REACH_HIDDEN" for a in (5, 6, 25, 89, 90)},
    **{a: "PAPER" for a in (13, 82, 83)},
    **{a: "SIGNAL" for a in (23, 31, 67, 69, 70, 71, 72, 77)},
    **{a: "FACE_EAR" for a in (18, 19, 61, 62)},
}
# Two-person actions, for the desk-mate model (later)
NTU_PAIR = {56: "GIVE", 57: "TOUCH_POCKET", 117: "WHISPER", 118: "EXCHANGE"}


def coco_to_vigil(keypoints: np.ndarray) -> np.ndarray:
    """COCO-17 ``[..., 17, 3]`` (x, y, conf) to the 9 joints ``[..., 9, 3]``."""
    kp = np.asarray(keypoints, dtype=np.float32)
    out = np.zeros(kp.shape[:-2] + (NUM_JOINTS, 3), dtype=np.float32)
    face = kp[..., COCO_FACE, :]
    weight = face[..., 2:3]
    total = weight.sum(axis=-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[..., 0, :2] = np.where(total > 0, (face[..., :2] * weight).sum(axis=-2) / np.maximum(total, 1e-6), 0.0)
    out[..., 0, 2] = face[..., 2].max(axis=-1)
    for j, name in enumerate(JOINTS[1:], start=1):
        out[..., j, :] = kp[..., COCO_BODY[name], :]
    return out


def kinect_to_vigil(joints: np.ndarray) -> np.ndarray:
    """Kinect 25-joint ``[..., 25, 3]`` (x, y, z in metres) to the 9 joints ``[..., 9, 3]`` in 3D."""
    kp = np.asarray(joints, dtype=np.float32)
    return np.stack([kp[..., KINECT[name], :] for name in JOINTS], axis=-2)
