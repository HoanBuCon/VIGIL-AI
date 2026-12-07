"""State of the Classroom demo runtime: modes, states, the status snapshot and its publishing helpers."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from classroom_monitor.contracts import CapabilityMode, review_incident_from_classroom_event
from classroom_monitor.models import ClassroomEvent

logger = logging.getLogger("VigilDemoRuntime")


class DemoMode(str, Enum):
    LIVE = "LIVE"
    REPLAY = "REPLAY"


class DemoState(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    STOPPED = "STOPPED"
    COMPLETED = "COMPLETED"
    ERROR = "ERROR"


@dataclass
class DemoStatus:
    state: str = DemoState.IDLE.value
    run_id: str = ""
    preset: str = ""
    mode: str = DemoMode.LIVE.value
    debug_overlay: bool = False
    behavior_labels: bool = False
    frame_index: int = 0
    total_frames: int = 0
    source_timestamp_ms: float = 0.0
    video_duration_ms: float = 0.0
    source_fps: float = 30.0
    processing_fps: float = 0.0
    realtime_factor: float = 0.0
    occupied_seats: int = 0
    suspicious_seats: int = 0
    active_review_incidents: int = 0
    emitted_review_incidents: int = 0
    session_id: Optional[str] = None
    inference_mode: str = CapabilityMode.ERROR.value
    capability_health: Dict[str, str] = field(default_factory=dict)
    persistence_health: str = "UNKNOWN"
    last_error: Optional[str] = None
    stage_ms: Dict[str, float] = field(default_factory=dict)  # rolling average per stage of the loop
    stride: Optional[int] = None                               # every n-th frame; None = as many as the machine can
    skipped_frames: int = 0                                    # frames not analysed to stay live (auto mode)
    room_code: str = ""                                        # the room this runtime analyses
    source_kind: str = "FILE"                                  # FILE (a video) or CAMERA (stream / device)
    source_status: str = ""                                    # camera: CONNECTING, LIVE, RECONNECTING, STOPPED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_ms": dict(self.stage_ms),
            "stride": self.stride,
            "skipped_frames": self.skipped_frames,
            "room_code": self.room_code,
            "source_kind": self.source_kind,
            "source_status": self.source_status,
            "state": self.state,
            "run_id": self.run_id,
            "preset": self.preset,
            "mode": self.mode,
            "debug_overlay": self.debug_overlay,
            "behavior_labels": self.behavior_labels,
            "frame_index": self.frame_index,
            "total_frames": self.total_frames,
            "source_timestamp_ms": round(self.source_timestamp_ms, 1),
            "video_duration_ms": round(self.video_duration_ms, 1),
            "source_fps": round(self.source_fps, 2),
            "processing_fps": round(self.processing_fps, 2),
            "realtime_factor": round(self.realtime_factor, 2),
            "occupied_seats": self.occupied_seats,
            "suspicious_seats": self.suspicious_seats,
            "active_review_incidents": self.active_review_incidents,
            "emitted_review_incidents": self.emitted_review_incidents,
            "session_id": self.session_id,
            "inference_mode": self.inference_mode,
            "capability_health": dict(self.capability_health),
            "persistence_health": self.persistence_health,
            "last_error": self.last_error,
        }


def max_live_rooms() -> int:
    """Rooms analysed at the same time on this Hub (VIGIL_MAX_LIVE_ROOMS, default 3).

    Each LIVE room holds its own YOLO model on the GPU and shares the head-pose model; an RTX 4060
    keeps about 3 rooms of 1080p video live. Raise it on a bigger GPU."""
    try:
        return max(1, int(os.getenv("VIGIL_MAX_LIVE_ROOMS", "3")))
    except ValueError:
        return 3


def notify_frame(runtime, annotated_frame, frame, frame_idx: int, source_ts_ms: float, metrics: dict) -> None:
    """Hand one frame to every frame callback of the runtime (a failing callback never stops the worker)."""
    for cb in runtime._callback_snapshot("frame"):
        try:
            cb(annotated_frame, frame, frame_idx, source_ts_ms, metrics)
        except Exception:
            pass


def notify_status(runtime) -> None:
    """Hand the current status to every status callback of the runtime."""
    for cb in runtime._callback_snapshot("status"):
        try:
            cb(runtime.status)
        except Exception:
            pass


def publish_event(runtime, event: ClassroomEvent, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Record or update an incident in runtime memory and notify callbacks."""
    if metadata:
        event.metadata.update(metadata)
    incident = review_incident_from_classroom_event(
        event,
        session_id=runtime.status.session_id or getattr(runtime, "_db_session_id", None) or "UNPERSISTED",
        capability_health=runtime.status.capability_health,
    )
    ev_dict = incident.to_dict()
    # Preserve DB/evidence adapter fields which are not part of perception.
    if metadata:
        ev_dict.update(metadata)

    with runtime._lock:
        existing_idx = next((i for i, e in enumerate(runtime.emitted_events_list) if e.get("event_id") == event.event_id), None)
        if existing_idx is not None:
            runtime.emitted_events_list[existing_idx] = ev_dict
        else:
            runtime.emitted_events_list.append(ev_dict)
        runtime.emitted_events[event.event_id] = ev_dict
        runtime.status.emitted_review_incidents = len(runtime.emitted_events_list)

    for cb in runtime._callback_snapshot("event"):
        try:
            cb(event, ev_dict)
        except Exception as exc:
            logger.warning("Demo event callback failed: %s", exc)
    return ev_dict
