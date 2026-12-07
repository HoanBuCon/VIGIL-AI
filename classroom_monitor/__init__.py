"""VIGIL AI — Classroom Cheating Detection & Surveillance Package.

Pose-based proctoring models, Kalman multi-object tracking, spatial matching
and evidence video buffering. Import runtime modules directly (detector,
pipeline, demo, ...).
"""

from classroom_monitor.config import ClassroomConfig, DEFAULT_CONFIG
from classroom_monitor.models import (
    ClassroomDetection,
    ClassroomEvent,
    ContextSignal,
    Detection,
    EventStatus,
    FrameObservation,
    RoomRiskSummary,
    SeverityLevel,
    TrackState,
    TrackedDetection,
)
from classroom_monitor.spatial_matcher import KalmanBoxTracker, SpatialMatcher, compute_bbox_iou
from classroom_monitor.video_buffer import EvidenceVideoBuffer, VideoClipJob

__all__ = [
    "ClassroomConfig",
    "DEFAULT_CONFIG",
    "Detection",
    "ClassroomDetection",
    "TrackedDetection",
    "ClassroomEvent",
    "ContextSignal",
    "SeverityLevel",
    "EventStatus",
    "TrackState",
    "SpatialMatcher",
    "KalmanBoxTracker",
    "EvidenceVideoBuffer",
    "VideoClipJob",
    "FrameObservation",
    "RoomRiskSummary",
    "compute_bbox_iou",
]

__version__ = "2.0.0"
