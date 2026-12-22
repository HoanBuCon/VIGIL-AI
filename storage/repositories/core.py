"""Repository classes for sites, rooms, cameras and seat ROIs."""

from __future__ import annotations

import datetime
import json
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from storage.db_models import (
    Camera,
    ExamRoom,
    ExamSite,
    SeatROI,
)


class SiteRepository:
    """Operations for Exam Sites / Campus locations."""

    def __init__(self, db: Session):
        self.db = db

    def create(self, name: str, address: Optional[str] = None, contact_info: Optional[str] = None) -> ExamSite:
        site = ExamSite(name=name, address=address, contact_info=contact_info)
        self.db.add(site)
        self.db.commit()
        self.db.refresh(site)
        return site

    def get_by_id(self, site_id: str) -> Optional[ExamSite]:
        return self.db.query(ExamSite).filter(ExamSite.id == site_id).first()

    def list_all(self, active_only: bool = True) -> List[ExamSite]:
        q = self.db.query(ExamSite)
        if active_only:
            q = q.filter(ExamSite.is_active.is_(True))
        return q.all()


class RoomRepository:
    """Operations for Exam Classrooms."""

    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        name: str,
        site_id: Optional[str] = None,
        room_code: Optional[str] = None,
        building: Optional[str] = None,
        floor: Optional[str] = None,
        capacity: int = 30,
        description: Optional[str] = None,
        status: str = "active",
    ) -> ExamRoom:
        room = ExamRoom(
            name=name,
            site_id=site_id,
            room_code=room_code or name,
            building=building,
            floor=floor,
            capacity=capacity,
            description=description,
            status=status,
        )
        self.db.add(room)
        self.db.commit()
        self.db.refresh(room)
        return room

    def get_by_id(self, room_id: str) -> Optional[ExamRoom]:
        return self.db.query(ExamRoom).filter(ExamRoom.id == room_id).first()

    def get_by_code(self, room_code: str) -> Optional[ExamRoom]:
        return self.db.query(ExamRoom).filter(ExamRoom.room_code == room_code).first()

    def list_by_site(self, site_id: str) -> List[ExamRoom]:
        return self.db.query(ExamRoom).filter(ExamRoom.site_id == site_id).all()

    def list_all(self) -> List[ExamRoom]:
        return self.db.query(ExamRoom).all()

    def update(self, room_id: str, **kwargs) -> Optional[ExamRoom]:
        room = self.get_by_id(room_id)
        if room:
            for k, v in kwargs.items():
                if hasattr(room, k) and v is not None:
                    setattr(room, k, v)
            room.updated_at = datetime.datetime.utcnow()
            self.db.commit()
            self.db.refresh(room)
        return room


class CameraRepository:
    """Operations for Room Surveillance Cameras."""

    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        room_id: str,
        name: str,
        source_uri: str = "0",
        rtsp_url_protected: Optional[str] = None,
        position: str = "front_center",
        resolution: str = "1280x720",
        capture_fps: float = 30.0,
        inference_fps: float = 5.0,
        worker_id: Optional[str] = None,
        enabled: bool = True,
    ) -> Camera:
        cam = Camera(
            room_id=room_id,
            name=name,
            source_uri=source_uri,
            rtsp_url_protected=rtsp_url_protected or source_uri,
            position=position,
            resolution=resolution,
            capture_fps=capture_fps,
            inference_fps=inference_fps,
            worker_id=worker_id,
            enabled=enabled,
        )
        self.db.add(cam)
        self.db.commit()
        self.db.refresh(cam)
        return cam

    def get_by_id(self, camera_id: str) -> Optional[Camera]:
        return self.db.query(Camera).filter(Camera.id == camera_id).first()

    def list_by_room(self, room_id: str) -> List[Camera]:
        return self.db.query(Camera).filter(Camera.room_id == room_id).all()

    def list_all(self) -> List[Camera]:
        return self.db.query(Camera).all()

    def update_status(self, camera_id: str, status: str) -> Optional[Camera]:
        cam = self.get_by_id(camera_id)
        if cam:
            cam.status = status
            cam.last_seen_at = datetime.datetime.utcnow()
            self.db.commit()
            self.db.refresh(cam)
        return cam


class SeatRepository:
    """Operations for Seat ROI Polygons mapping physical exam desks."""

    def __init__(self, db: Session):
        self.db = db

    def create(
        self,
        room_id: str,
        seat_code: str,
        polygon_json: str | List[List[float]],
        camera_id: Optional[str] = None,
        seat_label: Optional[str] = None,
        context_json: Optional[str | Dict[str, Any]] = None,
        enabled: bool = True,
    ) -> SeatROI:
        poly_str = polygon_json if isinstance(polygon_json, str) else json.dumps(polygon_json)
        ctx_str = (
            context_json
            if isinstance(context_json, str)
            else (json.dumps(context_json) if context_json is not None else None)
        )
        seat = SeatROI(
            room_id=room_id,
            camera_id=camera_id,
            seat_code=seat_code,
            seat_label=seat_label or seat_code,
            polygon_json=poly_str,
            context_json=ctx_str,
            enabled=enabled,
        )
        self.db.add(seat)
        self.db.commit()
        self.db.refresh(seat)
        return seat

    def get_by_id(self, seat_id: str) -> Optional[SeatROI]:
        return self.db.query(SeatROI).filter(SeatROI.id == seat_id).first()

    def get_by_code(self, room_id: str, seat_code: str) -> Optional[SeatROI]:
        return (
            self.db.query(SeatROI)
            .filter(SeatROI.room_id == room_id, SeatROI.seat_code == seat_code)
            .first()
        )

    def list_by_room(self, room_id: str, enabled_only: bool = False) -> List[SeatROI]:
        q = self.db.query(SeatROI).filter(SeatROI.room_id == room_id)
        if enabled_only:
            q = q.filter(SeatROI.enabled.is_(True))
        return q.all()

    def list_by_camera(self, camera_id: str) -> List[SeatROI]:
        return self.db.query(SeatROI).filter(SeatROI.camera_id == camera_id).all()

    def bulk_upsert_for_camera(
        self, room_id: str, camera_id: str, seats_data: List[Dict[str, Any]], replace_missing: bool = True
    ) -> List[SeatROI]:
        """Atomically sync seat polygons for a given room/camera."""
        incoming_codes = {s["seat_code"] for s in seats_data}

        # If replace_missing is True, remove seats in this room/camera that are no longer in the payload
        if replace_missing:
            query = self.db.query(SeatROI).filter(SeatROI.room_id == room_id)
            if camera_id:
                query = query.filter((SeatROI.camera_id == camera_id) | (SeatROI.camera_id.is_(None)) | (SeatROI.camera_id == ""))
            for old_s in query.all():
                if old_s.seat_code not in incoming_codes:
                    self.db.delete(old_s)
            self.db.flush()

        results = []
        for s in seats_data:
            seat_code = s["seat_code"]
            existing = self.get_by_code(room_id, seat_code)
            poly_str = s["polygon_json"] if isinstance(s["polygon_json"], str) else json.dumps(s["polygon_json"])
            ctx_data = s.get("context_json")
            ctx_str = (
                ctx_data
                if isinstance(ctx_data, str)
                else (json.dumps(ctx_data) if ctx_data is not None else None)
            )
            if existing:
                existing.camera_id = camera_id
                existing.polygon_json = poly_str
                if ctx_str is not None:
                    existing.context_json = ctx_str
                existing.seat_label = s.get("seat_label", existing.seat_label)
                existing.enabled = s.get("enabled", True)
                existing.updated_at = datetime.datetime.utcnow()
                results.append(existing)
            else:
                new_seat = SeatROI(
                    room_id=room_id,
                    camera_id=camera_id,
                    seat_code=seat_code,
                    seat_label=s.get("seat_label", seat_code),
                    polygon_json=poly_str,
                    context_json=ctx_str,
                    enabled=s.get("enabled", True),
                )
                self.db.add(new_seat)
                results.append(new_seat)
        self.db.commit()
        return results

    def update(
        self,
        seat_id: str,
        seat_code: Optional[str] = None,
        seat_label: Optional[str] = None,
        polygon_json: Optional[str | List[List[float]]] = None,
        context_json: Optional[str | Dict[str, Any]] = None,
        enabled: Optional[bool] = None,
    ) -> Optional[SeatROI]:
        seat = self.get_by_id(seat_id)
        if not seat:
            return None
        if seat_code is not None:
            seat.seat_code = seat_code
        if seat_label is not None:
            seat.seat_label = seat_label
        if polygon_json is not None:
            seat.polygon_json = polygon_json if isinstance(polygon_json, str) else json.dumps(polygon_json)
        if context_json is not None:
            seat.context_json = (
                context_json
                if isinstance(context_json, str)
                else json.dumps(context_json)
            )
        if enabled is not None:
            seat.enabled = enabled
        seat.updated_at = datetime.datetime.utcnow()
        self.db.commit()
        self.db.refresh(seat)
        return seat

    def delete(self, seat_id: str) -> bool:
        seat = self.get_by_id(seat_id)
        if seat:
            self.db.delete(seat)
            self.db.commit()
            return True
        return False
