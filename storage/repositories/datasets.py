"""Repository classes for dataset collections and staged recording sessions."""

from __future__ import annotations

import json
from typing import List, Optional

from sqlalchemy.orm import Session

from storage.db_models import (
    DatasetCollection,
    DatasetItem,
    DatasetVersion,
    StagedRecordingSession,
    StagedScenarioChecklist,
)


class DatasetRepository:
    """Operations for versioned ML dataset curation, manifest generation, and export."""

    def __init__(self, db: Session):
        self.db = db

    def create_collection(
        self,
        name: str,
        task_type: str = "ACTOR_CLASSIFICATION",
        description: Optional[str] = None,
        created_by: str = "engineer",
    ) -> DatasetCollection:
        collection = DatasetCollection(
            name=name,
            task_type=task_type,
            description=description,
            created_by=created_by,
        )
        self.db.add(collection)
        self.db.commit()
        self.db.refresh(collection)
        return collection

    def get_collection(self, collection_id: str) -> Optional[DatasetCollection]:
        return (
            self.db.query(DatasetCollection)
            .filter(DatasetCollection.id == collection_id)
            .first()
        )

    def list_collections(self) -> List[DatasetCollection]:
        return self.db.query(DatasetCollection).order_by(DatasetCollection.created_at.desc()).all()

    def create_version(
        self,
        collection_id: str,
        version_tag: str,
        split_strategy: str = "GROUP_BY_SESSION",
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        export_format: str = "CLASSIFICATION_CROPS",
        export_path: Optional[str] = None,
        manifest_json: Optional[str] = None,
        total_items: int = 0,
        status: str = "READY",
    ) -> DatasetVersion:
        version = DatasetVersion(
            collection_id=collection_id,
            version_tag=version_tag,
            split_strategy=split_strategy,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            export_format=export_format,
            export_path=export_path,
            manifest_json=manifest_json,
            total_items=total_items,
            status=status,
        )
        self.db.add(version)
        self.db.commit()
        self.db.refresh(version)
        return version

    def get_version(self, version_id: str) -> Optional[DatasetVersion]:
        return self.db.query(DatasetVersion).filter(DatasetVersion.id == version_id).first()

    def list_versions(self, collection_id: Optional[str] = None) -> List[DatasetVersion]:
        q = self.db.query(DatasetVersion)
        if collection_id:
            q = q.filter(DatasetVersion.collection_id == collection_id)
        return q.order_by(DatasetVersion.created_at.desc()).all()

    def add_item(
        self,
        version_id: str,
        split: str,
        label: str,
        asset_id: Optional[str] = None,
        relative_path: Optional[str] = None,
        metadata_json: Optional[str] = None,
    ) -> DatasetItem:
        item = DatasetItem(
            version_id=version_id,
            asset_id=asset_id,
            split=split,
            label=label,
            relative_path=relative_path,
            metadata_json=metadata_json,
        )
        self.db.add(item)
        self.db.commit()
        self.db.refresh(item)
        return item

    def list_items(self, version_id: str, split: Optional[str] = None) -> List[DatasetItem]:
        q = self.db.query(DatasetItem).filter(DatasetItem.version_id == version_id)
        if split:
            q = q.filter(DatasetItem.split == split)
        return q.all()


class StagedSessionRepository:
    """Operations for structured staged/mock exam recording sessions."""

    def __init__(self, db: Session):
        self.db = db

    def create_session(
        self,
        session_code: str,
        script_name: str,
        room_id: Optional[str] = None,
        actor_names_json: Optional[str | List[str]] = None,
        target_video_path: Optional[str] = None,
        notes: Optional[str] = None,
    ) -> StagedRecordingSession:
        actors_str = actor_names_json if isinstance(actor_names_json, str) or actor_names_json is None else json.dumps(actor_names_json)
        sess = StagedRecordingSession(
            session_code=session_code,
            script_name=script_name,
            room_id=room_id,
            actor_names_json=actors_str,
            target_video_path=target_video_path,
            notes=notes,
            status="PLANNED",
        )
        self.db.add(sess)
        self.db.commit()
        self.db.refresh(sess)
        return sess

    def get_session(self, session_id: str) -> Optional[StagedRecordingSession]:
        return (
            self.db.query(StagedRecordingSession)
            .filter(StagedRecordingSession.id == session_id)
            .first()
        )

    def list_sessions(self) -> List[StagedRecordingSession]:
        return self.db.query(StagedRecordingSession).order_by(StagedRecordingSession.recorded_at.desc()).all()

    def add_scenario(
        self,
        session_id: str,
        scenario_code: str,
        title: str,
        expected_behavior: str,
        seat_code: Optional[str] = None,
        target_start_ms: float = 0.0,
        target_end_ms: float = 0.0,
        notes: Optional[str] = None,
    ) -> StagedScenarioChecklist:
        scen = StagedScenarioChecklist(
            session_id=session_id,
            scenario_code=scenario_code,
            title=title,
            expected_behavior=expected_behavior,
            seat_code=seat_code,
            target_start_ms=target_start_ms,
            target_end_ms=target_end_ms,
            notes=notes,
            status="PENDING",
        )
        self.db.add(scen)
        self.db.commit()
        self.db.refresh(scen)
        return scen

    def update_scenario(self, checklist_id: str, **kwargs) -> Optional[StagedScenarioChecklist]:
        scen = (
            self.db.query(StagedScenarioChecklist)
            .filter(StagedScenarioChecklist.id == checklist_id)
            .first()
        )
        if scen:
            for k, v in kwargs.items():
                if hasattr(scen, k) and v is not None:
                    setattr(scen, k, v)
            self.db.commit()
            self.db.refresh(scen)
        return scen

    def list_scenarios_by_session(self, session_id: str) -> List[StagedScenarioChecklist]:
        return (
            self.db.query(StagedScenarioChecklist)
            .filter(StagedScenarioChecklist.session_id == session_id)
            .order_by(StagedScenarioChecklist.target_start_ms.asc())
            .all()
        )
