"""Repository layer for VIGIL AI (package).

Re-exports every repository class so ``from storage.repositories import X`` keeps working.
"""

from __future__ import annotations

# Names the former single-module storage.repositories exposed through its own imports,
# kept so existing from storage.repositories import <name> lines keep working.
import datetime
import json
import logging
from typing import Any, Dict, List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from classroom_monitor.models import ClassroomEvent
from storage.db_models import (
    AuditLog,
    Camera,
    DatasetCollection,
    DatasetItem,
    DatasetVersion,
    DetectionEvent,
    EventReview,
    EvidenceFile,
    ExamRoom,
    ExamSession,
    ExamSite,
    ImageAnnotationRevision,
    MediaAsset,
    SeatROI,
    StagedRecordingSession,
    StagedScenarioChecklist,
    TemporalEpisodeAnnotation,
    WorkerNode,
)

logger = logging.getLogger("Repositories")

from storage.repositories.core import SiteRepository, RoomRepository, CameraRepository, SeatRepository
from storage.repositories.sessions import SessionRepository, EventRepository, TemporalEpisodeRepository
from storage.repositories.review import ReviewRepository, AuditLogRepository
from storage.repositories.workers import WorkerRepository
from storage.repositories.statistics import StatisticsRepository
from storage.repositories.media import MediaAssetRepository, ImageRevisionRepository
from storage.repositories.datasets import DatasetRepository, StagedSessionRepository
