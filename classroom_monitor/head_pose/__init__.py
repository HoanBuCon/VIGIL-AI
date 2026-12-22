"""Head orientation providers, crop extraction and per-seat gates.

Canonical angle conventions are SUBJECT-centric (the candidate's own left/right, as in the
annotation guideline and the ground truth): yaw < 0 = turns to their left, yaw > 0 = their
right, pitch > 0 = down. 6DRepNet already reports this convention.
"""

from classroom_monitor.head_pose.base import HeadOrientationEstimate, HeadOrientationProvider
from classroom_monitor.head_pose.crop import HeadCropExtractor
from classroom_monitor.head_pose.factory import create_head_pose_provider
from classroom_monitor.head_pose.gates import AdaptiveYawBaseline, HeadOffsetBaseline, HeadPoseSampleGate
from classroom_monitor.head_pose.heuristic import PoseHeuristicHeadOrientationProvider
from classroom_monitor.head_pose.sixdrepnet_provider import (
    SIXDREPNET_INPUT,
    SixDRepNetHeadOrientationProvider,
    sixdrepnet_input,
)

__all__ = [
    "AdaptiveYawBaseline",
    "HeadCropExtractor",
    "HeadOffsetBaseline",
    "HeadOrientationEstimate",
    "HeadOrientationProvider",
    "HeadPoseSampleGate",
    "PoseHeuristicHeadOrientationProvider",
    "SIXDREPNET_INPUT",
    "SixDRepNetHeadOrientationProvider",
    "create_head_pose_provider",
    "sixdrepnet_input",
]
