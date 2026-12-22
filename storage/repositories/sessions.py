"""Repository classes for exam sessions, detection events and temporal episodes."""

from __future__ import annotations

import datetime
import json
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from classroom_monitor.models import ClassroomEvent
from storage.db_models import (
    DetectionEvent,
    EvidenceFile,
    ExamSession,
    TemporalEpisodeAnnotation,
)


class SessionRepository:
    """Operations for Active and Completed Exam Sessions."""

    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        room_id: str,
        exam_name: str,
        subject_code: Optional[str] = None,
        camera_id: Optional[str] = None,
        start_time: Optional[datetime.datetime] = None,
        end_time: Optional[datetime.datetime] = None,
        status: str = "running",
    ) -> ExamSession:
        session = ExamSession(
            room_id=room_id,
            camera_id=camera_id,
            exam_name=exam_name,
            subject_code=subject_code,
            start_time=start_time or datetime.datetime.utcnow(),
            end_time=end_time,
            started_at=datetime.datetime.utcnow(),
            status=status,
        )
        self.db.add(session)
        self.db.commit()
        self.db.refresh(session)
        return session

    def get_by_id(self, session_id: str) -> Optional[ExamSession]:
        return self.db.query(ExamSession).filter(ExamSession.id == session_id).first()

    def start_session(self, session_id: str) -> Optional[ExamSession]:
        session = self.get_by_id(session_id)
        if session:
            session.status = "RUNNING"
            session.started_at = datetime.datetime.utcnow()
            self.db.commit()
            self.db.refresh(session)
        return session

    def stop_session(self, session_id: str, status: str = "COMPLETED") -> Optional[ExamSession]:
        session = self.get_by_id(session_id)
        if session:
            session.status = status
            session.ended_at = datetime.datetime.utcnow()
            self.db.commit()
            self.db.refresh(session)
        return session

    def recalculate_risk_score(self, session_id: str) -> int:
        """Aggregate total events and compute a normalized session risk index (0 - 100)."""
        session = self.get_by_id(session_id)
        if not session:
            return 0
        events = (
            self.db.query(DetectionEvent)
            .filter(DetectionEvent.session_id == session_id)
            .all()
        )
        total_risk = 0
        weights = {"CRITICAL": 35, "HIGH": 25, "MEDIUM": 15, "LOW": 5}
        for ev in events:
            total_risk += weights.get(ev.severity.upper(), 10)
        risk = min(100, total_risk)
        session.risk_score = risk
        session.total_events = len(events)
        self.db.commit()
        return risk


class EventRepository:
    """Operations for Detected AI Proctoring Events."""

    def __init__(self, db: Session):
        self.db = db

    def create_from_domain_event(
        self,
        session_id: str,
        event: ClassroomEvent,
        room_id: Optional[str] = None,
        camera_id: Optional[str] = None,
        seat_id: Optional[str] = None,
        risk_score: int = 75,
        primary_signal: Optional[str] = None,
        model_version: str = "yolo11n-pose",
        config_version: str = "school-prototype-v1",
    ) -> DetectionEvent:
        """Persist a Domain ClassroomEvent as an SQL Record with idempotency."""
        existing = (
            self.db.query(DetectionEvent)
            .filter(DetectionEvent.event_id == event.event_id)
            .first()
        )
        if existing:
            return existing

        db_event = DetectionEvent(
            session_id=session_id,
            room_id=room_id,
            camera_id=camera_id,
            seat_id=seat_id,
            event_id=event.event_id,
            track_id=event.track_id,
            event_type="SUSPICIOUS_BEHAVIOR",
            primary_signal=primary_signal or event.behavior,
            behavior=event.behavior,
            severity=event.severity,
            risk_score=risk_score,
            confidence_avg=event.confidence_avg,
            confidence_peak=event.confidence_peak,
            start_frame=event.start_frame,
            end_frame=event.end_frame,
            duration_seconds=event.duration_seconds,
            bbox_json=json.dumps(event.bbox) if event.bbox else None,
            status="PENDING",
            review_status="PENDING",
            model_version=model_version,
            config_version=config_version,
            room_context=event.room_context,
            reviewer_note=event.reviewer_note,
        )
        self.db.add(db_event)
        self.db.commit()
        self.db.refresh(db_event)

        # Attach Evidence file record if available
        if event.evidence_path or event.evidence_video_path:
            evi = EvidenceFile(
                event_id=db_event.id,
                file_path=event.evidence_video_path or event.evidence_path or "",
                snapshot_path=event.evidence_path,
                video_path=event.evidence_video_path,
                file_type="video/mp4" if event.evidence_video_path else "image/jpeg",
                status="READY",
            )
            self.db.add(evi)
            self.db.commit()

        return db_event

    record_event = create_from_domain_event

    def get_by_id(self, event_pk: str) -> Optional[DetectionEvent]:
        return self.db.query(DetectionEvent).filter(DetectionEvent.id == event_pk).first()

    def get_by_event_id(self, event_id: str) -> Optional[DetectionEvent]:
        return self.db.query(DetectionEvent).filter(DetectionEvent.event_id == event_id).first()

    def list_by_session(
        self,
        session_id: str,
        severity: Optional[str] = None,
        review_status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[DetectionEvent]:
        q = self.db.query(DetectionEvent).filter(DetectionEvent.session_id == session_id)
        if severity:
            q = q.filter(DetectionEvent.severity == severity)
        if review_status:
            q = q.filter(DetectionEvent.review_status == review_status)
        return q.order_by(DetectionEvent.created_at.desc()).offset(offset).limit(limit).all()

    def list_all_filtered(
        self,
        room_id: Optional[str] = None,
        session_id: Optional[str] = None,
        seat_id: Optional[str] = None,
        severity: Optional[str] = None,
        review_status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[DetectionEvent]:
        q = self.db.query(DetectionEvent)
        if room_id:
            q = q.filter(DetectionEvent.room_id == room_id)
        if session_id:
            q = q.filter(DetectionEvent.session_id == session_id)
        if seat_id:
            q = q.filter(DetectionEvent.seat_id == seat_id)
        if severity:
            q = q.filter(DetectionEvent.severity == severity)
        if review_status:
            q = q.filter(DetectionEvent.review_status == review_status)
        return q.order_by(DetectionEvent.created_at.desc()).offset(offset).limit(limit).all()

    def update_review(
        self, event_id: str, status: str, reviewer_note: str = ""
    ) -> Optional[DetectionEvent]:
        """Update review decision on an event (backward compatible)."""
        ev = self.get_by_id(event_id) or self.get_by_event_id(event_id)
        if ev:
            ev.review_status = status.upper()
            ev.status = status.upper()
            ev.reviewer_note = reviewer_note
            self.db.commit()
            self.db.refresh(ev)
        return ev


class TemporalEpisodeRepository:
    """Operations for millisecond ground-truth temporal episodes and AI comparisons."""

    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        asset_id: str,
        episode_type: str,
        start_ms: float,
        peak_ms: float,
        end_ms: float,
        seat_id: Optional[str] = None,
        seat_code: Optional[str] = None,
        target_neighbor_id: Optional[str] = None,
        confidence: float = 1.0,
        is_ai_proposal: bool = False,
        ai_match_iou: float = 0.0,
        reviewer_id: str = "annotator",
        review_status: str = "ACCEPTED",
        notes: Optional[str] = None,
    ) -> TemporalEpisodeAnnotation:
        duration_ms = max(0.0, end_ms - start_ms)
        episode = TemporalEpisodeAnnotation(
            asset_id=asset_id,
            seat_id=seat_id,
            seat_code=seat_code,
            episode_type=episode_type,
            start_ms=start_ms,
            peak_ms=peak_ms,
            end_ms=end_ms,
            duration_ms=duration_ms,
            target_neighbor_id=target_neighbor_id,
            confidence=confidence,
            is_ai_proposal=is_ai_proposal,
            ai_match_iou=ai_match_iou,
            reviewer_id=reviewer_id,
            review_status=review_status,
            notes=notes,
        )
        self.db.add(episode)
        self.db.commit()
        self.db.refresh(episode)
        return episode

    def get_by_id(self, episode_id: str) -> Optional[TemporalEpisodeAnnotation]:
        return (
            self.db.query(TemporalEpisodeAnnotation)
            .filter(TemporalEpisodeAnnotation.id == episode_id)
            .first()
        )

    def list_by_asset(
        self,
        asset_id: str,
        seat_id: Optional[str] = None,
        is_ai_proposal: Optional[bool] = None,
    ) -> List[TemporalEpisodeAnnotation]:
        q = self.db.query(TemporalEpisodeAnnotation).filter(TemporalEpisodeAnnotation.asset_id == asset_id)
        if seat_id:
            q = q.filter(TemporalEpisodeAnnotation.seat_id == seat_id)
        if is_ai_proposal is not None:
            q = q.filter(TemporalEpisodeAnnotation.is_ai_proposal == is_ai_proposal)
        return q.order_by(TemporalEpisodeAnnotation.start_ms.asc()).all()

    def update(self, episode_id: str, **kwargs) -> Optional[TemporalEpisodeAnnotation]:
        ep = self.get_by_id(episode_id)
        if ep:
            for k, v in kwargs.items():
                if hasattr(ep, k) and v is not None:
                    setattr(ep, k, v)
            if ep.end_ms and ep.start_ms:
                ep.duration_ms = max(0.0, ep.end_ms - ep.start_ms)
            ep.updated_at = datetime.datetime.utcnow()
            self.db.commit()
            self.db.refresh(ep)
        return ep

    def delete(self, episode_id: str) -> bool:
        ep = self.get_by_id(episode_id)
        if ep:
            self.db.delete(ep)
            self.db.commit()
            return True
        return False

    def compare_human_vs_ai(self, asset_id: str, iou_threshold: float = 0.30) -> Dict[str, Any]:
        """Compute Temporal IoU matching, precision, recall, and overlap between Human and AI proposals."""
        human_eps = (
            self.db.query(TemporalEpisodeAnnotation)
            .filter(
                TemporalEpisodeAnnotation.asset_id == asset_id,
                TemporalEpisodeAnnotation.is_ai_proposal.is_(False),
                TemporalEpisodeAnnotation.review_status != "REJECTED",
            )
            .all()
        )
        ai_eps = (
            self.db.query(TemporalEpisodeAnnotation)
            .filter(
                TemporalEpisodeAnnotation.asset_id == asset_id,
                TemporalEpisodeAnnotation.is_ai_proposal.is_(True),
            )
            .all()
        )

        matched_pairs = []
        matched_ai_ids = set()
        matched_human_ids = set()

        for h in human_eps:
            best_iou = 0.0
            best_ai = None
            for a in ai_eps:
                if a.id in matched_ai_ids:
                    continue
                # Optional: Match on seat_code if both present
                if h.seat_code and a.seat_code and h.seat_code != a.seat_code:
                    continue

                # Compute Temporal IoU
                inter = max(0.0, min(h.end_ms, a.end_ms) - max(h.start_ms, a.start_ms))
                union = max(h.end_ms, a.end_ms) - min(h.start_ms, a.start_ms)
                iou = inter / union if union > 0 else 0.0

                if iou > best_iou:
                    best_iou = iou
                    best_ai = a

            if best_iou >= iou_threshold and best_ai is not None:
                matched_ai_ids.add(best_ai.id)
                matched_human_ids.add(h.id)
                latency_ms = best_ai.start_ms - h.start_ms
                matched_pairs.append({
                    "human_episode_id": h.id,
                    "ai_episode_id": best_ai.id,
                    "seat_code": h.seat_code or best_ai.seat_code,
                    "human_type": h.episode_type,
                    "ai_type": best_ai.episode_type,
                    "human_range_ms": [h.start_ms, h.end_ms],
                    "ai_range_ms": [best_ai.start_ms, best_ai.end_ms],
                    "temporal_iou": round(best_iou, 3),
                    "start_latency_ms": round(latency_ms, 1),
                    "is_label_match": h.episode_type == best_ai.episode_type,
                })

        tp = len(matched_pairs)
        fn = len(human_eps) - len(matched_human_ids)
        fp = len(ai_eps) - len(matched_ai_ids)

        precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp == 0 and len(human_eps) == 0 else 0.0)
        recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if tp == 0 and len(human_eps) == 0 else 0.0)
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        avg_iou = (sum(p["temporal_iou"] for p in matched_pairs) / tp) if tp > 0 else 0.0

        return {
            "asset_id": asset_id,
            "total_human_episodes": len(human_eps),
            "total_ai_proposals": len(ai_eps),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1_score": round(f1_score, 3),
            "average_temporal_iou": round(avg_iou, 3),
            "matched_pairs": matched_pairs,
        }
