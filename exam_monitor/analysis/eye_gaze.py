from __future__ import annotations

import math

import numpy as np

from .face import point


# the eye is closed.  The eyelids are no reference: looking down, the upper lid drops with
# the iris and covers its top, so the iris centre seems close to the upper lid ("up").
# Measured on candidates looking at their screen vs. down at the desk: the corner offset
# goes from about -0.07 to +0.01..+0.07 (eye widths) and the opening from ~0.30 to ~0.15.
VERTICAL_MEASURE = 2  # stored with a calibration: a baseline from another measure is not reused
VERTICAL_CORNER_GAIN = 3.0
VERTICAL_CORNER_REF = -0.03
VERTICAL_OPENING_GAIN = 2.0
VERTICAL_OPENING_REF = 0.29


def iris_position(face, width: int = 1, height: int = 1) -> tuple[float, float, float]:
    if len(face) < 478:
        return 0.0, 0.0, 0.45
    scale = np.array([float(width), float(height)], dtype=np.float32)

    def vertical(center_index: int, a_index: int, b_index: int, upper_index: int, lower_index: int):
        """(iris offset below the corner line, eye opening), both in eye widths (pixel space)."""
        a, b = point(face, a_index) * scale, point(face, b_index) * scale
        axis = b - a
        eye_width = float(np.linalg.norm(axis))
        if eye_width < 1e-6:
            return 0.0, VERTICAL_OPENING_REF
        normal = np.array([-axis[1], axis[0]], dtype=np.float32) / eye_width
        if normal[1] < 0:
            normal = -normal  # points down the image
        offset = float(np.dot(point(face, center_index) * scale - (a + b) * 0.5, normal)) / eye_width
        lids = point(face, lower_index) * scale - point(face, upper_index) * scale
        return offset, float(np.linalg.norm(lids)) / eye_width

    def ratio(center_index: int, a_index: int, b_index: int) -> float:
        center = point(face, center_index)
        a = point(face, a_index)
        b = point(face, b_index)
        axis = b - a
        denom = float(np.dot(axis, axis))
        if denom < 1e-7:
            return 0.5
        return float(np.dot(center - a, axis) / denom)

    left_x = ratio(468, 33, 133)
    right_x = ratio(473, 362, 263)
    left_offset, left_opening = vertical(468, 33, 133, 159, 145)
    right_offset, right_opening = vertical(473, 362, 263, 386, 374)
    # Real sources are mirrored before analysis, so increasing x follows
    # the candidate's own right side. Do not invert this a second time.
    gaze_x = ((left_x + right_x) * 0.5 - 0.5) * 2.8
    # + = down, - = up (the calibrated screen position is subtracted later)
    gaze_y = (VERTICAL_CORNER_GAIN * ((left_offset + right_offset) * 0.5 - VERTICAL_CORNER_REF)
              + VERTICAL_OPENING_GAIN * (VERTICAL_OPENING_REF - (left_opening + right_opening) * 0.5))
    symmetry = 1.0 - min(1.0, abs(left_x - right_x) + abs(left_offset - right_offset) * 4.0)
    return float(gaze_x), float(gaze_y), float(0.55 + symmetry * 0.4)


def eye_direction(gaze_x: float, gaze_y: float) -> str:
    if eye_zone_score(gaze_x, gaze_y) <= 1.0:
        return "center"
    if abs(gaze_x) / 0.30 >= abs(gaze_y) / 0.34:
        return "right" if gaze_x > 0 else "left"
    return "down" if gaze_y > 0 else "up"


def eye_zone_score(gaze_x: float, gaze_y: float) -> float:
    """Distance from the calibrated safe ellipse; values above 1 are outside."""
    return float(math.sqrt((gaze_x / 0.30) ** 2 + (gaze_y / 0.34) ** 2))


def head_direction(yaw: float, pitch: float) -> str:
    if abs(yaw) < 15 and abs(pitch) < 13:
        return "center"
    if abs(yaw) >= abs(pitch) * 1.05:
        return "right" if yaw > 0 else "left"
    return "down" if pitch > 0 else "up"
