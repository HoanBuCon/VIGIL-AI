"""Head orientation estimate dataclass and the provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class HeadOrientationEstimate:
    """Standardized estimate of head 3D orientation and observation quality."""

    yaw: Optional[float] = None       # Degrees: negative = left, positive = right
    pitch: Optional[float] = None     # Degrees: positive = downward tilt
    roll: Optional[float] = None      # Degrees: lateral tilt
    quality: float = 0.0              # 0.0 (occluded/blurry) to 1.0 (crystal clear)
    source: str = "unknown"           # "pose_heuristic", "sixdrepnet", "unknown"

    @property
    def is_valid(self) -> bool:
        return self.yaw is not None and self.pitch is not None and self.quality > 0.20

    def to_dict(self) -> dict:
        return {
            "yaw": round(self.yaw, 2) if self.yaw is not None else None,
            "pitch": round(self.pitch, 2) if self.pitch is not None else None,
            "roll": round(self.roll, 2) if self.roll is not None else None,
            "quality": round(self.quality, 3),
            "source": self.source,
        }


class HeadOrientationProvider(ABC):
    """Abstract base class for all head orientation estimation providers."""

    def __init__(self, **kwargs):
        self.total_single_calls: int = 0
        self.total_batch_calls: int = 0
        self.total_model_forward_calls: int = 0
        self.total_crops_requested: int = 0
        self.total_crops_valid: int = 0
        self.total_crops_rejected: int = 0
        self.batch_sizes: List[int] = []
        self.forward_times_ms: List[float] = []      # model only (GPU work)
        self.preprocess_times_ms: List[float] = []   # crops -> input tensor (CPU work)

    def get_telemetry(self) -> Dict[str, Any]:
        """Return raw telemetry counters for verification and profiling."""
        avg_batch = float(np.mean(self.batch_sizes)) if self.batch_sizes else 0.0
        max_batch = int(max(self.batch_sizes)) if self.batch_sizes else 0
        avg_fwd = float(np.mean(self.forward_times_ms)) if self.forward_times_ms else 0.0
        avg_pre = float(np.mean(self.preprocess_times_ms)) if self.preprocess_times_ms else 0.0
        return {
            "estimate_single_calls": self.total_single_calls,
            "estimate_batch_calls": self.total_batch_calls,
            "model_forward_calls": self.total_model_forward_calls,
            "total_head_crops": self.total_crops_requested,
            "valid_head_crops": self.total_crops_valid,
            "rejected_head_crops": self.total_crops_rejected,
            "average_batch_size": round(avg_batch, 2),
            "max_batch_size": max_batch,
            "average_forward_ms": round(avg_fwd, 2),
            "average_preprocess_ms": round(avg_pre, 2),
        }

    @abstractmethod
    def estimate(
        self,
        keypoints: np.ndarray,
        bbox: Optional[Tuple[float, float, float, float]] = None,
        seat_baseline_yaw: float = 0.0,
        seat_baseline_pitch: float = 0.0,
        frame: Optional[np.ndarray] = None,
    ) -> HeadOrientationEstimate:
        """Estimate 3D head orientation for a single person detection."""
        pass

    def estimate_batch(
        self,
        requests: List[Dict[str, Any]],
        frame: Optional[np.ndarray] = None,
    ) -> Dict[str, HeadOrientationEstimate]:
        """Optional batched head pose estimation interface.

        Each request dictionary contains:
        {
            'seat_id': str,
            'keypoints': np.ndarray,
            'bbox': tuple,
            'seat_baseline_yaw': float,
            'seat_baseline_pitch': float
        }
        """
        self.total_batch_calls += 1
        self.total_crops_requested += len(requests)
        results = {}
        for req in requests:
            results[req["seat_id"]] = self.estimate(
                keypoints=req.get("keypoints"),
                bbox=req.get("bbox"),
                seat_baseline_yaw=req.get("seat_baseline_yaw", 0.0),
                seat_baseline_pitch=req.get("seat_baseline_pitch", 0.0),
                frame=frame,
            )
        return results
