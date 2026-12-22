from __future__ import annotations

import cv2
import numpy as np


def wrap_angle(value: float) -> float:
    while value > 90:
        value -= 180
    while value < -90:
        value += 180
    return value


def head_pose(face, width: int, height: int) -> tuple[float, float, float]:
    indices = [1, 152, 33, 263, 61, 291]
    image_points = np.array(
        [[face[i].x * width, face[i].y * height] for i in indices], dtype=np.float64
    )
    model_points = np.array(
        [
            (0.0, 0.0, 0.0),
            (0.0, -63.6, -12.5),
            (-43.3, 32.7, -26.0),
            (43.3, 32.7, -26.0),
            (-28.9, -28.9, -24.1),
            (28.9, -28.9, -24.1),
        ],
        dtype=np.float64,
    )
    focal = float(width)
    camera_matrix = np.array(
        [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64
    )
    success, rotation_vec, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0, 0.0
    rotation_matrix, _ = cv2.Rodrigues(rotation_vec)
    angles = cv2.RQDecomp3x3(rotation_matrix)[0]
    pitch, yaw, roll = (wrap_angle(float(value)) for value in angles)
    # solvePnP returns yaw in the mirrored image coordinate system. Keep
    # labels and the gaze arrow candidate-centric by reversing yaw here.
    return -yaw, pitch, roll
