"""Per-seat skeleton and head-pose sequences of a real classroom video.

The behaviour model is trained on re-projected NTU skeletons and checked on the demo rooms.
This module produces the "real" side: it drives ``SRSv2Pipeline`` itself frame by frame (so
pose, seat assignment, occlusion coasting, head-pose schedule, plausibility gate and yaw
baseline are exactly the production ones) and, after each analysed frame, reads what the
pipeline holds for every seat: the assigned person, the occupancy state and the cached head
sample.  Nothing is re-implemented here.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from classroom_monitor.behavior_model.skeleton import FPS, NUM_JOINTS, coco_to_vigil
from classroom_monitor.seat_manager import SeatState

# Occupancy state of a seat per frame, as a small int (the .npz stores these)
STATE_CODES: Dict[str, int] = {
    SeatState.UNKNOWN: 0,
    SeatState.EMPTY: 1,
    SeatState.OCCUPIED: 2,
    SeatState.OCCLUDED: 3,
    SeatState.MULTIPLE_PERSON: 4,
}
STATE_NAMES: Dict[int, str] = {v: k for k, v in STATE_CODES.items()}


@dataclass
class SeatSequences:
    """Everything one video yields, stacked over the seats (all share the same ``T`` frames)."""

    seat_codes: List[str]
    keypoints: np.ndarray  # float32 [S, T, 9, 3]  x, y px, conf (0 = missing)
    head: np.ndarray       # float32 [S, T, 2]     yaw, pitch degrees, NaN without a fresh sample
    state: np.ndarray      # int8    [S, T]        STATE_CODES
    t_ms: np.ndarray       # float64 [T]           video time of each analysed frame
    frame_size: Tuple[int, int]            # (width, height)
    polygons: Dict[str, List[List[float]]]  # seat code -> ROI polygon, px
    source_fps: float = 30.0
    step: int = 3  # every step-th source frame is analysed (sampling rate = source_fps / step)
    video_path: str = ""
    room_code: str = ""

    @property
    def num_frames(self) -> int:
        return int(self.t_ms.shape[0])

    @property
    def sample_fps(self) -> float:
        return self.source_fps / self.step

    def seat(self, seat_code: str) -> Dict[str, np.ndarray]:
        """One seat's sequence: ``keypoints [T,9,3]``, ``head [T,2]``, ``state [T]``, ``t_ms [T]``."""
        i = self.seat_codes.index(seat_code)
        return {"keypoints": self.keypoints[i], "head": self.head[i], "state": self.state[i], "t_ms": self.t_ms}

    def to_npz_arrays(self) -> Dict[str, np.ndarray]:
        return {
            "seat_codes": np.asarray(self.seat_codes),
            "keypoints": self.keypoints,
            "head": self.head,
            "state": self.state,
            "t_ms": self.t_ms,
        }

    def meta(self) -> Dict[str, Any]:
        return {
            "room_code": self.room_code,
            "video_path": self.video_path,
            "seat_codes": self.seat_codes,
            "polygons": self.polygons,
            "frame_size": list(self.frame_size),
            "source_fps": self.source_fps,
            "step": self.step,
            "sample_fps": self.sample_fps,
            "num_frames": self.num_frames,
            "state_codes": STATE_CODES,
        }


def sampling_step(source_fps: float, target_fps: float = FPS) -> int:
    """Source frames per analysed frame (3 for 30 fps video at 10 fps)."""
    return max(1, int(round(float(source_fps) / float(target_fps))))


def load_room_seats(db_path: Path, room_code: str, video_path: Path) -> List[Dict[str, Any]]:
    """The seats drawn on the calibration page for ``room_code``, read from the DB read-only.

    Same selection as ``seating._from_database`` (one camera: the one showing this video), but
    returned as ``seats_preset`` dictionaries so no database is opened for writing (``init_db``).
    """
    uri = f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        room = conn.execute("SELECT id FROM exam_rooms WHERE room_code = ?", (room_code,)).fetchone()
        if room is None:
            raise LookupError(f"Room {room_code} is not in {db_path}")
        rows = conn.execute(
            "SELECT s.seat_code, s.seat_label, s.polygon_json, s.context_json, s.camera_id, c.source_uri "
            "FROM seats s LEFT JOIN cameras c ON c.id = s.camera_id WHERE s.room_id = ? AND s.enabled = 1",
            (room["id"],),
        ).fetchall()
    finally:
        conn.close()
    cameras = {r["camera_id"] or "" for r in rows}
    if len(cameras) > 1:
        wanted = Path(str(video_path)).name.lower()
        keep = {r["camera_id"] or "" for r in rows if Path(str(r["source_uri"] or "").replace("\\", "/")).name.lower() == wanted}
        if len(keep) != 1:
            raise LookupError(f"Room {room_code} has seats on {len(cameras)} cameras, none unambiguously for {wanted}")
        rows = [r for r in rows if (r["camera_id"] or "") in keep]
    seats: List[Dict[str, Any]] = []
    for r in rows:
        context = json.loads(r["context_json"]) if r["context_json"] else {}
        seat = {"seat_code": r["seat_code"], "seat_label": r["seat_label"], "polygon_json": json.loads(r["polygon_json"])}
        seat.update({k: context[k] for k in ("desk_y", "baseline_yaw", "capacity", "camera_view") if context.get(k) is not None})
        seats.append(seat)
    return sorted(seats, key=lambda s: s["seat_code"])


def build_pipeline(config: Any, detector: Any = None, head_provider: Any = None) -> Tuple[Any, Any]:
    """The production pipeline of ``config`` (its ``seats_preset`` or the DB seats) and its seating."""
    from classroom_monitor.runtime_config import resolve_runtime_config
    from classroom_monitor.demo.seating import build_scene_seating
    from classroom_monitor.pipeline import SRSv2Pipeline
    from classroom_monitor.seat_manager import SeatManager

    seating = build_scene_seating(config)
    seat_mgr = SeatManager(room_id=config.room_code, camera_id=config.camera_id)
    seat_mgr.load_seats(seating.seat_defs)
    pipeline = SRSv2Pipeline(
        config=config,
        runtime_config=resolve_runtime_config(scene_profile=None, demo_config=config),
        seat_graph=seating.seat_graph,
        seat_manager=seat_mgr,
        detector=detector,
        head_provider=head_provider,
    )
    return pipeline, seating


def collect_sequences(
    frames: Iterable[Tuple[int, np.ndarray]],
    pipeline: Any,
    *,
    source_fps: float,
    step: int,
    progress: Optional[Callable[[int], None]] = None,
) -> SeatSequences:
    """Run ``pipeline`` over ``(frame_idx, frame)`` pairs (1-based index, already sub-sampled) and record every seat.

    Timestamps follow the demo runner: ``(frame_idx - 1) * 1000 / source_fps``.
    """
    seat_mgr = pipeline.seat_manager
    codes = sorted(seat_mgr.occupancies)
    kp_rows: List[np.ndarray] = []
    head_rows: List[np.ndarray] = []
    state_rows: List[np.ndarray] = []
    times: List[float] = []
    frame_size: Tuple[int, int] = (0, 0)

    for frame_idx, frame in frames:
        ts = (frame_idx - 1) * (1000.0 / source_fps)
        pipeline.process_frame(frame, frame_idx, ts)
        frame_size = (int(frame.shape[1]), int(frame.shape[0]))

        kp = np.zeros((len(codes), NUM_JOINTS, 3), dtype=np.float32)
        head = np.full((len(codes), 2), np.nan, dtype=np.float32)
        state = np.zeros(len(codes), dtype=np.int8)
        for i, code in enumerate(codes):
            occ = seat_mgr.occupancies[code]
            state[i] = STATE_CODES.get(occ.state, 0)
            det = occ.assigned_detection
            if det is not None and det.keypoints is not None and len(det.keypoints) >= 17:
                kp[i] = coco_to_vigil(np.asarray(det.keypoints, dtype=np.float32)[:17, :3])
            # The head sample the observation extractor would use at this frame (fresh, gated, baselined)
            cached = pipeline.seat_hpe_cache.get(code)
            if cached is not None and (ts - cached[1]) <= pipeline.hpe_max_age_ms and det is not None:
                est = cached[0]
                if est.yaw is not None and est.pitch is not None:
                    head[i] = (est.yaw, est.pitch)
        kp_rows.append(kp)
        head_rows.append(head)
        state_rows.append(state)
        times.append(ts)
        if progress is not None:
            progress(len(times))

    t = len(times)
    return SeatSequences(
        seat_codes=codes,
        keypoints=np.stack(kp_rows, axis=1) if t else np.zeros((len(codes), 0, NUM_JOINTS, 3), np.float32),
        head=np.stack(head_rows, axis=1) if t else np.zeros((len(codes), 0, 2), np.float32),
        state=np.stack(state_rows, axis=1) if t else np.zeros((len(codes), 0), np.int8),
        t_ms=np.asarray(times, dtype=np.float64),
        frame_size=frame_size,
        polygons={
            code: np.asarray(seat_mgr.seats[code].polygon, dtype=float).round(1).tolist() for code in codes
        },
        source_fps=float(source_fps),
        step=int(step),
    )


def video_frames(video_path: Path, step: int, max_frames: Optional[int] = None) -> Tuple[Iterable[Tuple[int, np.ndarray]], float]:
    """Every ``step``-th frame of a video as ``(1-based frame_idx, BGR frame)``, and the video's fps."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def gen() -> Iterable[Tuple[int, np.ndarray]]:
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                idx += 1
                if max_frames and idx > max_frames:
                    break
                if idx % step == 0:  # same rule as the demo runner's --stride
                    yield idx, frame
        finally:
            cap.release()

    return gen(), float(fps)


def extract_video_sequences(
    preset: str,
    db_path: Path = Path("data/vigil_proctoring.db"),
    *,
    target_fps: float = FPS,
    max_frames: Optional[int] = None,
    progress: Optional[Callable[[int], None]] = None,
) -> SeatSequences:
    """Seat sequences of a demo preset (``classroom-01``..): pose, seats and head pose as in production."""
    from classroom_monitor.demo.config import get_demo_config

    base = get_demo_config(preset)
    seats = load_room_seats(db_path, base.room_code, base.video_path)
    config = get_demo_config(preset, seats_preset=seats, save_evidence=False, stride=1)
    pipeline, _seating = build_pipeline(config)
    import cv2

    probe = cv2.VideoCapture(str(config.video_path))
    fps = probe.get(cv2.CAP_PROP_FPS) or 30.0
    probe.release()
    step = sampling_step(fps, target_fps)
    frames, fps = video_frames(config.video_path, step, max_frames)
    result = collect_sequences(frames, pipeline, source_fps=fps, step=step, progress=progress)
    result.video_path = str(config.video_path)
    result.room_code = config.room_code
    return result
