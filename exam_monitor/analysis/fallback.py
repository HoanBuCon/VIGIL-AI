from __future__ import annotations

import numpy as np

from ..models import AnalysisResult


def analyze_fallback(haar, gray: np.ndarray, timestamp: float, brightness: float) -> AnalysisResult:
    faces = haar.detectMultiScale(gray, scaleFactor=1.13, minNeighbors=5, minSize=(90, 90))
    face_box = None
    if len(faces):
        x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
        face_box = (int(x), int(y), int(w), int(h))
    return AnalysisResult(
        timestamp=timestamp,
        face_count=len(faces),
        direction="center" if len(faces) == 1 else "unknown",
        eye_direction="unknown",
        head_direction="center" if len(faces) == 1 else "unknown",
        confidence=0.55 if len(faces) == 1 else 0.0,
        brightness=brightness,
        calibrated=False,
        face_box=face_box,
        status_text="Đang dùng bộ phát hiện dự phòng" if len(faces) else "Không thấy khuôn mặt",
    )
