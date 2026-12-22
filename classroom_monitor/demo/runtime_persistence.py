"""Database persistence of the Classroom demo runtime: the exam session of a run and its incidents."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


from classroom_monitor.async_evidence_writer import compute_file_sha256
from classroom_monitor.contracts import (
    EvidenceStatus,
    HashStatus,
    review_incident_from_classroom_event,
)
from classroom_monitor.models import ClassroomEvent
from storage.database import SessionLocal, init_db
from storage.db_models import Camera, DetectionEvent, EvidenceFile, ExamRoom, ExamSession, ExamSite, SeatROI

from classroom_monitor.demo.runtime_state import DemoMode

logger = logging.getLogger("VigilDemoRuntime")


def init_db_session(runtime, preset: str, run_id: str, mode: str, session_id: Optional[str] = None) -> str:
    """Create (or, for a scheduled session, start) the ExamSession of this run."""
    from classroom_monitor.demo import runtime as rt  # patched names are looked up there

    init_db()
    db = SessionLocal()
    scheduled = db.get(ExamSession, session_id) if session_id else None
    session_id = scheduled.id if scheduled is not None else str(uuid.uuid4())
    try:
        demo_cfg = rt._run_config(preset)
        room_code = demo_cfg.room_code

        # Ensure room exists
        room = db.query(ExamRoom).filter(ExamRoom.room_code == room_code).first()
        if not room:
            site = db.query(ExamSite).first()
            if not site:
                site = ExamSite(name="Trường Đại học Demo", address="Khu Đô thị")
                db.add(site)
                db.commit()
                db.refresh(site)
            room = ExamRoom(name=f"Phòng {room_code}", site_id=site.id, room_code=room_code)
            db.add(room)
            db.commit()
            db.refresh(room)

        camera = (
            db.query(Camera)
            .filter(Camera.room_id == room.id, Camera.name == demo_cfg.camera_id)
            .first()
        )
        if camera is None:
            camera = Camera(
                room_id=room.id,
                name=demo_cfg.camera_id,
                source_uri=Path(demo_cfg.video_path).as_posix(),
                status="online",
            )
            db.add(camera)
            db.flush()

        if scheduled is not None:
            scheduled.camera_id = scheduled.camera_id or camera.id
            scheduled.status = "RUNNING"
            scheduled.started_at = datetime.utcnow()
            scheduled.ended_at = None
            scheduled.run_id = run_id
            scheduled.source_preset = preset.lower()
        else:
            db.add(ExamSession(
                id=session_id,
                room_id=room.id,
                camera_id=camera.id,
                # An analysis started from the Live monitor without a scheduled session:
                # named by what it is, the room and when (run_id stays in its own column)
                exam_name=(f"{'Phát lại phân tích' if mode == DemoMode.REPLAY.value else 'Phân tích trực tiếp'}"
                           f" · {room.name or room.room_code} · {datetime.now():%d/%m/%Y %H:%M}"),
                subject_code=room.room_code,
                status="RUNNING",
                run_id=run_id,
                source_preset=preset.lower(),
            ))
        db.commit()
        runtime._db_camera_id = camera.id
    except Exception as exc:
        logger.warning("Could not create DB ExamSession: %s", exc)
    finally:
        db.close()
    return session_id


def persist_or_update_event(
    runtime,
    event: ClassroomEvent,
    session_id: Optional[str],
    room_code: str,
    camera_id: str,
    evidence_dir: Path,
) -> Dict[str, Any]:
    """Save or update ClassroomEvent in SQLite & return clean dictionary representation."""
    incident = review_incident_from_classroom_event(
        event,
        session_id=session_id or "UNPERSISTED",
        capability_health=runtime.status.capability_health,
    )
    event_dict = incident.to_dict()

    # Generate relative evidence URLs
    snapshot_rel = None
    video_rel = None
    video_sha256 = None

    snapshot_exists = bool(event.evidence_path and Path(event.evidence_path).is_file())
    video_exists = bool(event.evidence_video_path and Path(event.evidence_video_path).is_file() and Path(event.evidence_video_path).stat().st_size > 0)
    if snapshot_exists:
        snapshot_rel = f"/api/v1/demo/events/{event.event_id}/evidence/snapshot"
    if video_exists:
        video_rel = f"/api/v1/demo/events/{event.event_id}/evidence/video"
        try:
            video_sha256 = compute_file_sha256(Path(event.evidence_video_path))
        except Exception:
            pass

    event_dict["snapshot_url"] = snapshot_rel
    event_dict["video_url"] = video_rel
    event_dict["video_sha256"] = video_sha256
    event_dict["hash_status"] = HashStatus.AVAILABLE_NOT_CHECKED.value if video_sha256 else HashStatus.NOT_AVAILABLE.value
    event_dict["evidence_status"] = event.metadata.get("evidence_status") or (
        EvidenceStatus.READY.value if snapshot_exists and (not event.evidence_video_path or video_exists)
        else EvidenceStatus.PENDING.value
    )
    event_dict["evidence_error"] = event.metadata.get("evidence_error")
    event_dict["review_status"] = "PENDING"
    event_dict["occurrence_count"] = event.metadata.get("occurrence_count", 1)
    event_dict["first_seen_ms"] = event.metadata.get("first_seen_ms", getattr(event, "timestamp_ms", 0.0) or 0.0)
    event_dict["behavior_start_ms"] = event.metadata.get("behavior_start_ms", event_dict["first_seen_ms"])
    event_dict["last_seen_ms"] = event.metadata.get("last_seen_ms", getattr(event, "timestamp_ms", 0.0) or 0.0)
    event_dict["peak_risk_score"] = float(event.metadata.get("peak_risk_score", event.metadata.get("risk_score", 0.0)) or 0.0)
    event_dict["primary_pattern"] = event.metadata.get("primary_pattern") or event.behavior

    # What a reviewer needs later, when the run is no longer in memory
    incident_metadata = json.dumps({
        "behavior_start_ms": event_dict["behavior_start_ms"],
        "first_seen_ms": event_dict["first_seen_ms"],
        "last_seen_ms": event_dict["last_seen_ms"],
        "occurrence_count": event_dict["occurrence_count"],
        "peak_risk_score": event_dict["peak_risk_score"],
        "supporting_cues": event.metadata.get("supporting_cues") or [],
        "focus": event.metadata.get("focus"),
        "clip_start_ms": event.metadata.get("clip_start_ms"),
    }, default=float)

    # Persist to SQLite
    try:
        db = SessionLocal()
        existing = db.query(DetectionEvent).filter(DetectionEvent.event_id == event.event_id).first()
        if existing:
            existing.incident_metadata_json = incident_metadata
            # Update in-place
            existing.risk_score = int(event_dict["peak_risk_score"])
            existing.severity = event.severity
            existing.supporting_patterns_json = json.dumps(event.metadata.get("supporting_pattern_ids", []))
            existing.reviewer_note = f"Occurrence x{event_dict['occurrence_count']}"
            db_event = existing
        else:
            # Find seat db id
            seat_obj = (
                db.query(SeatROI)
                .filter(SeatROI.seat_code == event.seat_id)
                .first()
            )
            seat_db_id = seat_obj.id if seat_obj else None
            room_obj = db.query(ExamRoom).filter(ExamRoom.room_code == room_code).first()
            room_db_id = room_obj.id if room_obj else None
            camera_obj = None
            if room_obj is not None:
                camera_obj = (
                    db.query(Camera)
                    .filter(Camera.room_id == room_obj.id, Camera.name == camera_id)
                    .first()
                )

            db_event = DetectionEvent(
                id=str(uuid.uuid4()),
                session_id=session_id or str(uuid.uuid4()),
                room_id=room_db_id,
                camera_id=(camera_obj.id if camera_obj else getattr(runtime, "_db_camera_id", None)),
                seat_id=seat_db_id,
                event_id=event.event_id,
                track_id=event.track_id or 0,
                event_type="REVIEW_INCIDENT",
                primary_signal=event.behavior,
                behavior=event.behavior,
                primary_pattern=event_dict["primary_pattern"],
                supporting_patterns_json=json.dumps(event.metadata.get("supporting_pattern_ids", [])),
                observation_quality=event.confidence_peak,
                severity=event.severity,
                risk_score=int(event_dict["peak_risk_score"]),
                confidence_avg=event.confidence_avg,
                confidence_peak=event.confidence_peak,
                duration_seconds=event.duration_seconds,
                bbox_json=json.dumps(event.bbox) if event.bbox else None,
                status="FLAGGED_FOR_HUMAN_REVIEW",
                review_status="PENDING",
                room_context=event.room_context,
                incident_metadata_json=incident_metadata,
            )
            db.add(db_event)
            db.flush()

        # Attach or update the one evidence lifecycle record.
        if event.evidence_path or event.evidence_video_path:
            evi = db.query(EvidenceFile).filter(EvidenceFile.event_id == db_event.id).first()
            if evi is None:
                evi = EvidenceFile(
                    event_id=db_event.id,
                    file_path=event.evidence_video_path or event.evidence_path or "",
                )
                db.add(evi)
            evi.file_path = event.evidence_video_path or event.evidence_path or ""
            evi.snapshot_path = event.evidence_path
            evi.video_path = event.evidence_video_path
            evi.video_sha256 = video_sha256
            evi.file_type = "video/mp4" if event.evidence_video_path else "image/jpeg"
            evi.file_size_bytes = Path(event.evidence_video_path).stat().st_size if video_exists else 0
            evi.status = event_dict["evidence_status"]
            evi.error_message = event_dict["evidence_error"]
        db.commit()
    except Exception as exc:
        if "db" in locals():
            db.rollback()
        logger.error("Database event persistence failed for %s: %s", event.event_id, exc)
        with runtime._lock:
            runtime.status.persistence_health = "ERROR"
        event_dict["persistence_error"] = str(exc)
    else:
        with runtime._lock:
            runtime.status.persistence_health = "READY"
    finally:
        if "db" in locals():
            db.close()

    return event_dict
