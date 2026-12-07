"""Create a copy of a calibrated room with other Seat ROIs (the original room is not touched).

    venv/Scripts/python.exe scripts/create_roi_copy_room.py --room CLASSROOM-03 --rois data/behavior/roi_v2/classroom-03.json \
        --new-code CLASSROOM-03-V2 --new-name "Classroom 03 (ROI v2)"

The copy gets its own camera on the same video and the same seat codes / labels / context as the original, so ground
truth keyed by seat code stays valid.  Writes go through the application's repositories into the database in
DATABASE_URL (default: data/vigil_proctoring.db); back that file up first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", required=True)
    ap.add_argument("--rois", type=Path, required=True)
    ap.add_argument("--new-code", required=True)
    ap.add_argument("--new-name", required=True)
    a = ap.parse_args()
    from storage.database import SessionLocal
    from storage.db_models import Camera, ExamRoom, SeatROI
    from storage.repositories import SeatRepository

    polygons = json.loads(a.rois.read_text(encoding="utf-8"))["polygons"]
    db = SessionLocal()
    try:
        src = db.query(ExamRoom).filter(ExamRoom.room_code == a.room).one()
        if db.query(ExamRoom).filter(ExamRoom.room_code == a.new_code).first() is not None:
            raise SystemExit(f"{a.new_code} already exists")
        seats = db.query(SeatROI).filter(SeatROI.room_id == src.id, SeatROI.enabled == True).all()  # noqa: E712
        cam_ids = {s.camera_id for s in seats}
        if len(cam_ids) != 1:
            raise SystemExit(f"{a.room} seats are on {len(cam_ids)} cameras")
        cam = db.query(Camera).filter(Camera.id == cam_ids.pop()).one()
        room = ExamRoom(site_id=src.site_id, room_code=a.new_code, name=a.new_name, capacity=src.capacity,
                        description=f"Copy of {a.room} with Seat ROIs derived from the video (scripts/derive_seat_rois.py)",
                        status=src.status, is_active=src.is_active)
        db.add(room)
        db.commit()
        camera = Camera(room_id=room.id, name=cam.name, source_uri=cam.source_uri, position=cam.position,
                        resolution=cam.resolution, capture_fps=cam.capture_fps, inference_fps=cam.inference_fps,
                        enabled=cam.enabled, status=cam.status)
        db.add(camera)
        db.commit()
        repo = SeatRepository(db)
        for s in seats:
            poly = polygons[s.seat_code]
            repo.create(room_id=room.id, seat_code=s.seat_code, polygon_json=[[round(x, 1), round(y, 1)] for x, y in poly],
                        camera_id=camera.id, seat_label=s.seat_label, context_json=s.context_json, enabled=True)
        print(f"created {a.new_code} ({room.id}) with {len(seats)} seats on camera {camera.id}")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
