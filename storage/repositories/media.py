"""Repository classes for media assets and image annotation revisions."""

from __future__ import annotations

import datetime
import json
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from storage.db_models import (
    DatasetVersion,
    ImageAnnotationRevision,
    MediaAsset,
    TemporalEpisodeAnnotation,
)


class MediaAssetRepository:
    """Operations for raw media assets (images, videos) indexed non-destructively."""

    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        file_path: str,
        relative_path: str,
        file_name: str,
        asset_type: str = "IMAGE",
        original_split: Optional[str] = None,
        width: int = 0,
        height: int = 0,
        fps: float = 0.0,
        total_frames: int = 0,
        duration_seconds: float = 0.0,
        sha256_hash: Optional[str] = None,
        annotations_count: int = 0,
        metadata_json: Optional[str] = None,
    ) -> MediaAsset:
        asset = MediaAsset(
            asset_type=asset_type,
            file_path=file_path,
            relative_path=relative_path,
            file_name=file_name,
            original_split=original_split,
            width=width,
            height=height,
            fps=fps,
            total_frames=total_frames,
            duration_seconds=duration_seconds,
            sha256_hash=sha256_hash,
            annotations_count=annotations_count,
            metadata_json=metadata_json,
        )
        self.db.add(asset)
        self.db.commit()
        self.db.refresh(asset)
        return asset

    def get_by_id(self, asset_id: str) -> Optional[MediaAsset]:
        return self.db.query(MediaAsset).filter(MediaAsset.id == asset_id).first()

    def get_by_relative_path(self, relative_path: str) -> Optional[MediaAsset]:
        return self.db.query(MediaAsset).filter(MediaAsset.relative_path == relative_path).first()

    def list_all(
        self,
        asset_type: Optional[str] = None,
        original_split: Optional[str] = None,
        audit_status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[MediaAsset]:
        q = self.db.query(MediaAsset)
        if asset_type:
            q = q.filter(MediaAsset.asset_type == asset_type)
        if original_split:
            q = q.filter(MediaAsset.original_split == original_split)
        if audit_status:
            q = q.filter(MediaAsset.audit_status == audit_status)
        return q.order_by(MediaAsset.created_at.asc()).offset(offset).limit(limit).all()

    def count(
        self,
        asset_type: Optional[str] = None,
        original_split: Optional[str] = None,
        audit_status: Optional[str] = None,
    ) -> int:
        q = self.db.query(MediaAsset)
        if asset_type:
            q = q.filter(MediaAsset.asset_type == asset_type)
        if original_split:
            q = q.filter(MediaAsset.original_split == original_split)
        if audit_status:
            q = q.filter(MediaAsset.audit_status == audit_status)
        return q.count()

    def update_audit_status(self, asset_id: str, audit_status: str) -> Optional[MediaAsset]:
        asset = self.get_by_id(asset_id)
        if asset:
            asset.audit_status = audit_status
            asset.updated_at = datetime.datetime.utcnow()
            self.db.commit()
            self.db.refresh(asset)
        return asset

    def get_summary(self) -> Dict[str, Any]:
        """Aggregate audit metrics, dataset status, and progress statistics."""
        total_images = self.count(asset_type="IMAGE")
        total_videos = self.count(asset_type="VIDEO")
        audited_images = self.count(asset_type="IMAGE", audit_status="AUDITED")
        flagged_images = self.count(asset_type="IMAGE", audit_status="FLAGGED")
        unaudited_images = self.count(asset_type="IMAGE", audit_status="UNAUDITED")

        # Split breakdown
        splits = {}
        for split_name in ["train", "val", "test", "demo", "staged"]:
            cnt = self.count(original_split=split_name)
            if cnt > 0:
                splits[split_name] = cnt

        # Total revisions
        total_revisions = self.db.query(ImageAnnotationRevision).count()
        ambiguous_count = self.db.query(ImageAnnotationRevision).filter(ImageAnnotationRevision.is_ambiguous.is_(True)).count()
        total_episodes = self.db.query(TemporalEpisodeAnnotation).count()
        human_episodes = self.db.query(TemporalEpisodeAnnotation).filter(TemporalEpisodeAnnotation.is_ai_proposal.is_(False)).count()
        ai_proposals = self.db.query(TemporalEpisodeAnnotation).filter(TemporalEpisodeAnnotation.is_ai_proposal.is_(True)).count()
        total_versions = self.db.query(DatasetVersion).count()

        audit_percentage = round((audited_images / total_images * 100.0), 1) if total_images > 0 else 0.0

        return {
            "total_images": total_images,
            "total_videos": total_videos,
            "audited_images": audited_images,
            "flagged_images": flagged_images,
            "unaudited_images": unaudited_images,
            "audit_percentage": audit_percentage,
            "splits": splits,
            "total_revisions": total_revisions,
            "ambiguous_annotations_count": ambiguous_count,
            "total_episodes": total_episodes,
            "human_episodes_count": human_episodes,
            "ai_proposals_count": ai_proposals,
            "dataset_versions_count": total_versions,
        }


class ImageRevisionRepository:
    """Operations for non-destructive human review/corrections on bounding box datasets."""

    def __init__(self, db: Session):
        self.db = db

    def save_revision(
        self,
        asset_id: str,
        bbox_index: int,
        original_class: str,
        reviewed_class: str,
        bbox_json: str | List[float],
        is_ambiguous: bool = False,
        is_rejected: bool = False,
        posture_tags_json: Optional[str | List[str]] = None,
        audit_notes: Optional[str] = None,
        reviewer_id: str = "annotator",
    ) -> ImageAnnotationRevision:
        bbox_str = bbox_json if isinstance(bbox_json, str) else json.dumps(bbox_json)
        tags_str = posture_tags_json if isinstance(posture_tags_json, str) or posture_tags_json is None else json.dumps(posture_tags_json)

        # Check existing revision for this bbox index
        existing = (
            self.db.query(ImageAnnotationRevision)
            .filter(
                ImageAnnotationRevision.asset_id == asset_id,
                ImageAnnotationRevision.bbox_index == bbox_index,
            )
            .first()
        )
        if existing:
            existing.reviewed_class = reviewed_class
            existing.bbox_json = bbox_str
            existing.is_ambiguous = is_ambiguous
            existing.is_rejected = is_rejected
            existing.posture_tags_json = tags_str
            existing.audit_notes = audit_notes
            existing.reviewer_id = reviewer_id
            existing.reviewed_at = datetime.datetime.utcnow()
            revision = existing
        else:
            revision = ImageAnnotationRevision(
                asset_id=asset_id,
                bbox_index=bbox_index,
                original_class=original_class,
                reviewed_class=reviewed_class,
                bbox_json=bbox_str,
                is_ambiguous=is_ambiguous,
                is_rejected=is_rejected,
                posture_tags_json=tags_str,
                audit_notes=audit_notes,
                reviewer_id=reviewer_id,
                reviewed_at=datetime.datetime.utcnow(),
            )
            self.db.add(revision)

        # Mark parent asset as AUDITED
        asset = self.db.query(MediaAsset).filter(MediaAsset.id == asset_id).first()
        if asset:
            asset.audit_status = "FLAGGED" if is_ambiguous or is_rejected else "AUDITED"
            asset.updated_at = datetime.datetime.utcnow()

        self.db.commit()
        self.db.refresh(revision)
        return revision

    def list_by_asset(self, asset_id: str) -> List[ImageAnnotationRevision]:
        return (
            self.db.query(ImageAnnotationRevision)
            .filter(ImageAnnotationRevision.asset_id == asset_id)
            .order_by(ImageAnnotationRevision.bbox_index.asc())
            .all()
        )

    def list_all(self, limit: int = 100, offset: int = 0) -> List[ImageAnnotationRevision]:
        return (
            self.db.query(ImageAnnotationRevision)
            .order_by(ImageAnnotationRevision.reviewed_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
