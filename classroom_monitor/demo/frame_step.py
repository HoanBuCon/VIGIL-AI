"""Per-frame steps shared by the CLI runner (``runner.py``) and the web ``DemoRuntime`` (``runtime.py``).

Only the code that is identical in both callers lives here.  Pacing, HUD rendering, streaming, DB writes,
status publishing and stage timing stay with the caller, which also decides the order around these calls.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List

import cv2


def analyse_frame(pipeline: Any, pacer: Any, frame: Any, frame_idx: int, timestamp_ms: float) -> Any:
    """Run the pipeline on one frame, then tell the pacer the frame was analysed.  Returns the frame result."""
    frame_result = pipeline.process_frame(frame, frame_idx, timestamp_ms)
    pacer.analysed_frame(timestamp_ms)
    return frame_result


def record_incident(
    event: Any,
    *,
    all_events: List[Any],
    evidence_buffer: Any,
    evidence_dir: Path,
    frame: Any,
    frame_idx: int,
    timestamp_ms: float,
    save_evidence: bool,
    prefer_event_frame: bool = False,
    require_written: bool = False,
) -> Any:
    """Append ``event`` to ``all_events`` and, when evidence is on, trigger its clip and write its snapshot.

    Returns the clip job (``None`` when ``save_evidence`` is off).  The snapshot is
    ``<evidence_dir>/<event_id>_snapshot.jpg`` and ``event.evidence_path`` is set to it.
    ``prefer_event_frame``: snapshot the frame the pipeline attached to the event, when there is one.
    ``require_written``: only set ``evidence_path`` when ``cv2.imwrite`` succeeded.
    """
    all_events.append(event)
    if not save_evidence:
        return None
    clip_job = evidence_buffer.trigger_clip(
        event_id=event.event_id,
        track_id=event.track_id,
        behavior=event.behavior,
        frame_idx=frame_idx,
        timestamp_ms=timestamp_ms,
    )
    snapshot_path = evidence_dir / f"{event.event_id}_snapshot.jpg"
    snapshot_frame = frame
    if prefer_event_frame and getattr(event, "evidence_frame", None) is not None:
        snapshot_frame = event.evidence_frame
    written = cv2.imwrite(str(snapshot_path), snapshot_frame)
    if written or not require_written:
        event.evidence_path = str(snapshot_path)
    return clip_job
