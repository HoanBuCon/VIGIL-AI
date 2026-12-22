"""Zero-shot 2D keypoint geometric head orientation provider."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from classroom_monitor.detector import calculate_head_pose_yaw_pitch
from classroom_monitor.head_pose.base import HeadOrientationEstimate, HeadOrientationProvider


class PoseHeuristicHeadOrientationProvider(HeadOrientationProvider):
    """Zero-shot 2D keypoint geometric head orientation provider."""

    def __init__(self, min_kp_conf: float = 0.30, min_quality: float = 0.20, **kwargs):
        super().__init__(**kwargs)
        self.min_kp_conf = min_kp_conf
        self.min_quality = min_quality

    def estimate(
        self,
        keypoints: np.ndarray,
        bbox: Optional[Tuple[float, float, float, float]] = None,
        seat_baseline_yaw: float = 0.0,
        seat_baseline_pitch: float = 0.0,
        frame: Optional[np.ndarray] = None,
    ) -> HeadOrientationEstimate:
        """Estimate relative Head Yaw and Pitch from 2D facial keypoints."""
        self.total_single_calls += 1
        if keypoints is None or len(keypoints) < 5:
            return HeadOrientationEstimate(source="pose_heuristic", quality=0.0)

        raw_yaw, raw_pitch = calculate_head_pose_yaw_pitch(keypoints)
        # The keypoint geometry is image-space (nose toward image-right is
        # positive).  This provider needs a visible face, i.e. a camera facing
        # the candidate, where image-right is the candidate's LEFT.
        if raw_yaw is not None:
            raw_yaw = -raw_yaw

        # Quality derived from head landmark visibility
        head_confidences = [kp[2] for kp in keypoints[:5] if kp[2] > 0]
        quality = float(np.mean(head_confidences)) if head_confidences else 0.0

        if quality < self.min_quality:
            return HeadOrientationEstimate(source="pose_heuristic", quality=quality)

        if raw_yaw is None or raw_pitch is None:
            return HeadOrientationEstimate(
                yaw=raw_yaw,
                pitch=raw_pitch,
                quality=quality,
                source="pose_heuristic_partial",
            )

        # Subtract Seat Baseline perspective offset
        relative_yaw = float(np.clip(raw_yaw - seat_baseline_yaw, -90.0, 90.0))
        relative_pitch = float(np.clip(raw_pitch - seat_baseline_pitch, -45.0, 60.0))

        return HeadOrientationEstimate(
            yaw=relative_yaw,
            pitch=relative_pitch,
            roll=0.0,
            quality=quality,
            source="pose_heuristic",
        )

    def estimate_batch(
        self,
        requests: List[Dict[str, Any]],
        frame: Optional[np.ndarray] = None,
    ) -> Dict[str, HeadOrientationEstimate]:
        """Fast vectorized 2D keypoint estimation for all seats."""
        self.total_batch_calls += 1
        self.total_crops_requested += len(requests)
        self.total_crops_valid += len(requests)
        self.batch_sizes.append(len(requests))

        results: Dict[str, HeadOrientationEstimate] = {}
        for req in requests:
            s_id = req["seat_id"]
            results[s_id] = self.estimate(
                keypoints=req.get("keypoints"),
                bbox=req.get("bbox"),
                seat_baseline_yaw=req.get("seat_baseline_yaw", 0.0),
                seat_baseline_pitch=req.get("seat_baseline_pitch", 0.0),
                frame=frame,
            )
        return results
