"""Head Orientation Provider Abstraction and Implementations.

Implements Scope 03 (FR-PER-003, FR-PER-004) and Scope 06 of SRS v2.0:
- Pluggable HeadOrientationProvider interface with backward-compatible signature.
- PoseHeuristicHeadOrientationProvider: Zero-shot 2D keypoint geometric baseline.
- SixDRepNetHeadOrientationProvider: Pretrained 6DRepNet 3D head pose estimator.
- HeadCropExtractor: Unknown-safe head ROI extraction with bounding box safeguards.
- Canonical angle conventions are SUBJECT-centric (the candidate's own left/right,
  as in the annotation guideline and the ground truth):
  * yaw < 0: candidate turns to THEIR left
  * yaw > 0: candidate turns to THEIR right
  * pitch > 0: DOWN
  6DRepNet already reports this convention (verified on real classroom crops: with
  the camera facing the candidates, positive yaw turns the face toward image-left).
  Seat neighbours are expressed in the same subject-centric terms (see SeatGraph).
- Seat-perspective relative yaw/pitch baseline subtraction.

Compatibility module: the implementation lives in the classroom_monitor.head_pose package.
"""

from __future__ import annotations

import logging
import os  # noqa: F401
import threading  # noqa: F401
import time  # noqa: F401
from abc import ABC, abstractmethod  # noqa: F401
from collections import deque  # noqa: F401
from dataclasses import dataclass, replace  # noqa: F401
from typing import Any, Deque, Dict, List, Optional, Set, Tuple  # noqa: F401

import cv2  # noqa: F401
import numpy as np  # noqa: F401


from classroom_monitor.head_pose.base import HeadOrientationEstimate, HeadOrientationProvider
from classroom_monitor.head_pose.crop import HeadCropExtractor
from classroom_monitor.head_pose.factory import create_head_pose_provider
from classroom_monitor.head_pose.gates import (
    AdaptiveYawBaseline,
    HeadOffsetBaseline,
    HeadPoseSampleGate,
    _GateState,
)
from classroom_monitor.head_pose.heuristic import PoseHeuristicHeadOrientationProvider
from classroom_monitor.head_pose.sixdrepnet_provider import (
    SIXDREPNET_INPUT,
    SixDRepNetHeadOrientationProvider,
    _BATCH_BUCKETS,
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    _pad_batch,
    sixdrepnet_input,
)
from classroom_monitor.detector import calculate_head_pose_yaw_pitch  # noqa: F401

logger = logging.getLogger("HeadPoseProvider")
