"""Unknown-safe head ROI crop extraction from YOLO-Pose keypoints."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class HeadCropExtractor:
    """Robust, unknown-safe head ROI crop extractor from YOLO-Pose keypoints.

    A crop is produced only when the face itself is visible (nose and at least
    one eye).  Back-of-head, deeply bowed or body-only crops are UNKNOWN: a
    head-pose model applied to them returns large, meaningless yaw values.
    """

    def __init__(
        self,
        min_kp_conf: float = 0.30,
        min_crop_size: int = 24,
        padding_ratio: float = 0.45,
        require_face_landmarks: bool = True,
    ):
        self.min_kp_conf = min_kp_conf
        self.min_crop_size = min_crop_size
        self.padding_ratio = padding_ratio
        self.require_face_landmarks = require_face_landmarks

    def extract_crop(
        self,
        frame: Optional[np.ndarray],
        keypoints: Optional[np.ndarray],
        bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[Optional[np.ndarray], float]:
        """Extract a valid head crop and calculate quality metric."""
        if frame is None or frame.size == 0:
            return None, 0.0

        h, w = frame.shape[:2]
        crop_box = None
        quality = 0.0

        face_visible = True
        if keypoints is not None and len(keypoints) >= 5 and self.require_face_landmarks:
            nose_ok = keypoints[0][2] >= self.min_kp_conf
            eye_ok = keypoints[1][2] >= self.min_kp_conf or keypoints[2][2] >= self.min_kp_conf
            face_visible = bool(nose_ok and eye_ok)

        if keypoints is not None and len(keypoints) >= 5 and face_visible:
            head_kps = keypoints[:5]
            valid_kps = [kp for kp in head_kps if kp[2] >= self.min_kp_conf]
            if len(valid_kps) >= 2:
                xs = [kp[0] for kp in valid_kps]
                ys = [kp[1] for kp in valid_kps]
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                head_w = max_x - min_x
                head_h = max_y - min_y

                pad_x = max(head_w * self.padding_ratio, 16.0)
                pad_y = max(head_h * self.padding_ratio, 16.0)

                x1 = int(max(0, min_x - pad_x))
                y1 = int(max(0, min_y - pad_y))
                x2 = int(min(w, max_x + pad_x))
                y2 = int(min(h, max_y + pad_y))

                if (x2 - x1) >= self.min_crop_size and (y2 - y1) >= self.min_crop_size:
                    crop_box = (x1, y1, x2, y2)
                    quality = float(np.clip(np.mean([kp[2] for kp in valid_kps]), 0.0, 1.0))

        # No bounding-box fallback: the upper part of a person box contains
        # shoulders/torso, and head pose estimated from it is not a head pose.
        if crop_box is None:
            return None, 0.0

        x1, y1, x2, y2 = crop_box
        crop = frame[y1:y2, x1:x2]
        return crop, quality
