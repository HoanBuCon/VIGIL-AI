"""Repository classes for human review decisions and audit logs."""

from __future__ import annotations

import datetime
import json
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from storage.db_models import (
    AuditLog,
    DetectionEvent,
    EventReview,
)


class ReviewRepository:
    """Operations for Human-in-the-Loop Proctor Reviews."""

    def __init__(self, db: Session):
        self.db = db

    def submit_review(
        self,
        event_pk: str,
        reviewer_id: str,
        decision: str,
        reason_code: Optional[str] = None,
        note: str = "",
    ) -> EventReview:
        """Submit proctor review and update parent event review_status."""
        event = self.db.query(DetectionEvent).filter(DetectionEvent.id == event_pk).first()
        if not event:
            raise ValueError(f"Event not found with pk: {event_pk}")

        review = self.db.query(EventReview).filter(EventReview.event_id == event_pk).first()
        if review:
            review.reviewer_id = reviewer_id
            review.decision = decision
            review.reason_code = reason_code
            review.note = note
            review.reviewed_at = datetime.datetime.utcnow()
        else:
            review = EventReview(
                event_id=event_pk,
                reviewer_id=reviewer_id,
                decision=decision,
                reason_code=reason_code,
                note=note,
                reviewed_at=datetime.datetime.utcnow(),
            )
            self.db.add(review)

        event.review_status = decision
        event.status = decision
        event.reviewer_note = note
        self.db.commit()
        self.db.refresh(review)
        return review

    def get_by_event_id(self, event_pk: str) -> Optional[EventReview]:
        return self.db.query(EventReview).filter(EventReview.event_id == event_pk).first()


class AuditLogRepository:
    """Operations for System Audit Trail."""

    def __init__(self, db: Session):
        self.db = db

    def log_action(
        self,
        actor_id: str,
        action: str,
        resource_type: str,
        resource_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AuditLog:
        meta_str = json.dumps(metadata) if metadata else None
        entry = AuditLog(
            actor_id=actor_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            metadata_json=meta_str,
            timestamp=datetime.datetime.utcnow(),
        )
        self.db.add(entry)
        self.db.commit()
        self.db.refresh(entry)
        return entry

    def list_recent(self, limit: int = 100) -> List[AuditLog]:
        return self.db.query(AuditLog).order_by(AuditLog.timestamp.desc()).limit(limit).all()
