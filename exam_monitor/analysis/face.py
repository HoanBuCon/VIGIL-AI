from __future__ import annotations

import numpy as np


def face_area(face) -> float:
    xs = [item.x for item in face]
    ys = [item.y for item in face]
    return (max(xs) - min(xs)) * (max(ys) - min(ys))


def face_box(face, width: int, height: int) -> tuple[int, int, int, int]:
    xs = [int(item.x * width) for item in face]
    ys = [int(item.y * height) for item in face]
    x1, y1 = max(0, min(xs)), max(0, min(ys))
    x2, y2 = min(width - 1, max(xs)), min(height - 1, max(ys))
    pad_x, pad_y = int((x2 - x1) * 0.08), int((y2 - y1) * 0.08)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width - x1, x2 - x1 + pad_x * 2),
        min(height - y1, y2 - y1 + pad_y * 2),
    )



def point(face, index: int) -> np.ndarray:
    return np.array([face[index].x, face[index].y], dtype=np.float32)
