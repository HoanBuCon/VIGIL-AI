"""Module-level constants and helpers shared by the VIGIL One desktop app."""

from __future__ import annotations
import hashlib
import threading
import uuid
from concurrent.futures import wait
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import cv2
from ..paths import app_data_dir, resource
from ..models import ProctorBookmark


APP_TITLE = "VIGIL One — Hỗ trợ giám sát thi trên máy tính"
LOGO_PATH = resource("assets", "V.png")
LIVE_THUMB_WIDTH = 640
DATA_DIR = app_data_dir()


def wait_for_worker_shutdown(
    worker: threading.Thread | None,
    stop_event: threading.Event,
    timeout: float = 5.0,
) -> bool:
    """Request cooperative stop and wait before saving or releasing resources."""
    stop_event.set()
    if worker is not None and worker.is_alive() and worker is not threading.current_thread():
        worker.join(timeout=timeout)
    return worker is None or not worker.is_alive()


def persist_local_bookmark(
    evidence_dir: Path,
    *,
    session_id: str,
    frame_id: int,
    session_elapsed_ms: float,
    frame,
    note: str,
    source_kind: str,
    source_ref: str,
    simulation: bool,
) -> ProctorBookmark:
    """Encode and atomically persist one Local frame outside the Tk thread."""
    bookmark_id = uuid.uuid4().hex[:12].upper()
    now = datetime.now().isoformat(timespec="milliseconds")
    height, width = frame.shape[:2]
    bookmark = ProctorBookmark(
        bookmark_id=bookmark_id,
        request_id=uuid.uuid4().hex,
        session_id=session_id,
        frame_id=frame_id,
        session_elapsed_ms=session_elapsed_ms,
        captured_at=now,
        created_at=now,
        note=note,
        source_kind=source_kind,
        source_ref=source_ref,
        simulation=simulation,
        coordinate_space={
            "name": "PREPARED_SOURCE_FRAME_PIXELS",
            "origin": "TOP_LEFT",
            "width": int(width),
            "height": int(height),
            "mirrored": source_kind in {"CAMERA", "VIDEO"},
        },
    )
    final_path = evidence_dir / f"{session_id}_BOOKMARK_{bookmark_id}.jpg"
    temp_path = evidence_dir / f".{session_id}_BOOKMARK_{bookmark_id}.tmp"
    try:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise OSError("Không thể mã hóa ảnh bookmark")
        payload = encoded.tobytes()
        temp_path.write_bytes(payload)
        temp_path.replace(final_path)
        bookmark.snapshot_path = str(final_path)
        bookmark.sha256 = hashlib.sha256(payload).hexdigest()
        bookmark.evidence_status = "READY"
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink()
        bookmark.evidence_status = "FAILED"
        bookmark.error_message = str(exc)
    return bookmark


def _with_offset(value: str | None) -> str | None:
    """Local wall-clock ISO text -> ISO with this computer's UTC offset (what the Hub expects)."""
    if not value:
        return value
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return value
    return (parsed if parsed.tzinfo else parsed.astimezone()).isoformat(timespec="milliseconds")
