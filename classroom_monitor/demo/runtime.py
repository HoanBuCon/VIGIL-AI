"""Unified SRS v2 Demo Runtime & Execution Engine.

Single Source of Truth for:
- Live SRS v2 Computer Vision Analysis (YOLO-Pose + 6DRepNet + Temporal Episodes + Incident Tracker)
- Recorded Analysis Replay (Synchronized event playback from precomputed artifacts)
- Web MJPEG Video Stream
- WebSocket Telemetry & Incident Broadcasting
- SQLite Database Persistence & Review Queue Management
- CLI Execution
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from classroom_monitor.contracts import (
    CapabilityMode,
)
from classroom_monitor.demo.config import (
    DEFAULT_PRESET,
    DemoVideoConfig,
    get_room_config,
    room_key,
    get_demo_config,
)
from classroom_monitor.camera_source import redact
from classroom_monitor.models import ClassroomEvent
from proctor_support.contracts import SourceProduct
from proctor_support.frame_store import CapturedFrame, FrameCaptureStore
from storage.database import SessionLocal
from storage.session_lifecycle import finish_session

# Collaborators the workers look up through this module (tests patch them here), kept importable.
from classroom_monitor.behavior_pattern_engine import BehaviorPatternEngine  # noqa: F401
from classroom_monitor.demo.exporter import export_demo_artifacts  # noqa: F401
from classroom_monitor.demo.renderer import DemoHUDOverlayRenderer  # noqa: F401
from classroom_monitor.detector import pose_detector_for  # noqa: F401
from classroom_monitor.head_pose_provider import create_head_pose_provider  # noqa: F401
from classroom_monitor.observation_extractor import ObservationExtractor  # noqa: F401
from classroom_monitor.pipeline import SRSv2Pipeline  # noqa: F401
from classroom_monitor.seat_manager import SeatManager  # noqa: F401
from classroom_monitor.seat_risk_tracker import SeatRiskTracker  # noqa: F401
from classroom_monitor.temporal_episode_engine import TemporalEpisodeEngine  # noqa: F401
from classroom_monitor.demo.runtime_live import CAMERA_CONNECT_TIMEOUT_S, run_live  # noqa: F401
from classroom_monitor.demo.runtime_persistence import init_db_session, persist_or_update_event
from classroom_monitor.demo.runtime_replay import run_replay
from classroom_monitor.demo.runtime_state import DemoMode, DemoState, DemoStatus, max_live_rooms, publish_event

logger = logging.getLogger("VigilDemoRuntime")

def _run_config(preset_or_room: str) -> DemoVideoConfig:
    """A demo preset or video (get_demo_config), else a room from the database (its camera)."""
    try:
        return get_demo_config(preset_or_room)
    except FileNotFoundError:
        return get_room_config(preset_or_room)




class DemoRuntime:
    """Thread-safe Classroom analysis of one room; one runtime per room, several rooms at once.

    ``get_instance(room)`` gives the runtime of a room (a demo preset or a room code), created on
    first use. ``get_instance()`` without a room gives the most recently started runtime, as every
    caller expected when there was a single one. Callbacks registered with ``register_global_*``
    apply to every room.
    """

    _instance: Optional[DemoRuntime] = None          # the most recently started (or the first) runtime
    _rooms: Dict[str, "DemoRuntime"] = {}            # room key -> runtime
    _registry_lock = threading.Lock()
    _global_callbacks: Dict[str, List[Callable[..., None]]] = {"frame": [], "event": [], "status": []}

    @classmethod
    def get_instance(cls, room: Optional[str] = None) -> DemoRuntime:
        with cls._registry_lock:
            if not room:
                if cls._instance is None:
                    cls._instance = cls()
                return cls._instance
            key = room_key(room)
            runtime = cls._rooms.get(key)
            if runtime is None:
                default = cls._instance
                # A single-room Hub keeps a single runtime: an idle runtime of no room is taken over
                if default is not None and not default.room and not default.is_active() \
                        and default not in cls._rooms.values():
                    runtime = default
                else:
                    runtime = cls()
                    if cls._instance is None:
                        cls._instance = runtime
                runtime.room = key
                cls._rooms[key] = runtime
            return runtime

    @classmethod
    def all_rooms(cls) -> Dict[str, "DemoRuntime"]:
        with cls._registry_lock:
            return dict(cls._rooms)

    @classmethod
    def active_rooms(cls) -> List[str]:
        return [key for key, runtime in cls.all_rooms().items() if runtime.is_active()]

    @classmethod
    def register_global_callback(cls, kind: str, cb: Callable[..., None]) -> None:
        with cls._registry_lock:
            if cb not in cls._global_callbacks[kind]:
                cls._global_callbacks[kind].append(cb)

    @classmethod
    def unregister_global_callback(cls, kind: str, cb: Callable[..., None]) -> None:
        with cls._registry_lock:
            if cb in cls._global_callbacks[kind]:
                cls._global_callbacks[kind].remove(cb)

    def is_active(self) -> bool:
        return self.status.state in (DemoState.RUNNING.value, DemoState.PAUSED.value) or bool(
            self._thread and self._thread.is_alive())

    def __init__(self):
        self.room = ""  # room key once a room uses this runtime
        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._callback_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

        self.status = DemoStatus()
        # Display-only overlays; read by the LIVE worker on every frame so the
        # web toggles take effect immediately.
        self.behavior_labels = False
        self.debug_overlay = False
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_raw_frame: Optional[np.ndarray] = None
        self.latest_jpeg: Optional[bytes] = None
        self.frame_capture_store = FrameCaptureStore()
        self.emitted_events: Dict[str, Dict[str, Any]] = {}  # event_id -> dict
        self.emitted_events_list: List[Dict[str, Any]] = []

        # Callbacks
        self._frame_callbacks: List[Callable[[np.ndarray, np.ndarray, int, float, dict], None]] = []
        self._event_callbacks: List[Callable[[ClassroomEvent, dict], None]] = []
        self._status_callbacks: List[Callable[[DemoStatus], None]] = []

    def register_frame_callback(self, cb: Callable[[np.ndarray, np.ndarray, int, float, dict], None]) -> None:
        with self._callback_lock:
            if cb not in self._frame_callbacks:
                self._frame_callbacks.append(cb)

    def register_event_callback(self, cb: Callable[[ClassroomEvent, dict], None]) -> None:
        with self._callback_lock:
            if cb not in self._event_callbacks:
                self._event_callbacks.append(cb)

    def register_status_callback(self, cb: Callable[[DemoStatus], None]) -> None:
        with self._callback_lock:
            if cb not in self._status_callbacks:
                self._status_callbacks.append(cb)

    def unregister_frame_callback(self, cb: Callable[..., None]) -> None:
        with self._callback_lock:
            if cb in self._frame_callbacks:
                self._frame_callbacks.remove(cb)

    def unregister_event_callback(self, cb: Callable[..., None]) -> None:
        with self._callback_lock:
            if cb in self._event_callbacks:
                self._event_callbacks.remove(cb)

    def unregister_status_callback(self, cb: Callable[..., None]) -> None:
        with self._callback_lock:
            if cb in self._status_callbacks:
                self._status_callbacks.remove(cb)

    def _callback_snapshot(self, kind: str) -> List[Callable[..., None]]:
        with self._callback_lock:
            own = list(getattr(self, f"_{kind}_callbacks"))
        with DemoRuntime._registry_lock:
            shared = [cb for cb in DemoRuntime._global_callbacks[kind] if cb not in own]
        return own + shared

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            self.status.behavior_labels = self.behavior_labels
            self.status.debug_overlay = self.debug_overlay
            return self.status.to_dict()

    def set_behavior_labels(self, enabled: bool) -> Dict[str, Any]:
        """Show or hide display-only behaviour tags on the live stream."""
        return self.set_overlay(behavior_labels=enabled)

    def set_overlay(
        self, behavior_labels: Optional[bool] = None, debug_overlay: Optional[bool] = None
    ) -> Dict[str, Any]:
        """Switch display-only overlays of the live stream; None leaves one unchanged."""
        with self._lock:
            if behavior_labels is not None:
                self.behavior_labels = bool(behavior_labels)
            if debug_overlay is not None:
                self.debug_overlay = bool(debug_overlay)
            self.status.behavior_labels = self.behavior_labels
            self.status.debug_overlay = self.debug_overlay
            return self.status.to_dict()

    def get_events(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.emitted_events_list)

    def get_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self.emitted_events.get(event_id)

    def add_or_update_event(self, event: ClassroomEvent, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Record or update an incident in runtime memory and notify callbacks."""
        return publish_event(self, event, metadata)

    _on_live_event = add_or_update_event

    def _persist_event_to_db(self, event: ClassroomEvent, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Test/Direct helper to persist or update event in DB."""
        if metadata:
            event.metadata.update(metadata)
        return self._persist_or_update_event(
            event=event,
            session_id=self.status.session_id or getattr(self, "_db_session_id", None),
            room_code=self.status.preset or "ROOM-01",
            camera_id="CAM-01",
            evidence_dir=Path("data/evidence"),
        )

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self.latest_jpeg

    def capture_latest_frame(self) -> CapturedFrame:
        """Create a short-lived token bound to the exact latest source frame."""
        with self._lock:
            if self.latest_raw_frame is None:
                raise RuntimeError("No Classroom frame is available to capture")
            if not self.status.run_id or not self.status.session_id:
                raise RuntimeError("No durable Classroom run is active")
            frame = self.latest_raw_frame.copy()
            run_id = self.status.run_id
            session_id = self.status.session_id
            frame_id = self.status.frame_index
            source_timestamp_ms = self.status.source_timestamp_ms
            source_kind = "RECORDED_REPLAY" if self.status.mode == DemoMode.REPLAY.value else "VIDEO"
            try:
                source_ref = redact(_run_config(self.status.preset).capture_source)
            except Exception:
                source_ref = self.status.preset
        return self.frame_capture_store.capture(
            frame,
            run_id=run_id,
            session_id=session_id,
            source_product=SourceProduct.CLASSROOM.value,
            source_kind=source_kind,
            source_ref=source_ref,
            frame_id=frame_id,
            source_timestamp_ms=source_timestamp_ms,
        )

    def get_captured_frame(self, capture_id: str) -> Optional[CapturedFrame]:
        return self.frame_capture_store.get(capture_id)

    def start(
        self,
        preset: str = DEFAULT_PRESET,
        mode: str = "LIVE",
        debug_overlay: bool = False,
        show_window: bool = False,
        max_frames: Optional[int] = None,
        stride: Optional[int] = None,
        allow_mock: bool = False,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Serialize starts so two inference workers can never overlap.

        ``session_id`` runs the analysis for a scheduled exam session instead
        of creating an ad-hoc demo session.
        """
        others = [key for key in DemoRuntime.active_rooms() if key != room_key(preset) and DemoRuntime._rooms.get(key) is not self]
        if len(others) >= max_live_rooms():
            raise RuntimeError(
                f"{len(others)} rooms are already being analysed ({', '.join(sorted(others))}); this Hub runs at most "
                f"{max_live_rooms()} at once (VIGIL_MAX_LIVE_ROOMS). Stop one first.")
        with DemoRuntime._registry_lock:
            DemoRuntime._instance = self
        with self._lifecycle_lock:
            return self._start_locked(
                preset=preset,
                mode=mode,
                debug_overlay=debug_overlay,
                show_window=show_window,
                max_frames=max_frames,
                stride=stride,
                allow_mock=allow_mock,
                session_id=session_id,
            )

    def _start_locked(
        self,
        preset: str = DEFAULT_PRESET,
        mode: str = "LIVE",
        debug_overlay: bool = False,
        show_window: bool = False,
        max_frames: Optional[int] = None,
        stride: Optional[int] = None,
        allow_mock: bool = False,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Start demo analysis in LIVE or REPLAY mode in a background worker thread."""
        with self._lock:
            if self.status.state in (DemoState.RUNNING.value, DemoState.PAUSED.value):
                # Stop existing run first
                self._stop_event.set()
                self._pause_event.clear()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                with self._lock:
                    self.status.state = DemoState.ERROR.value
                    self.status.last_error = "Previous demo worker did not terminate; new start refused"
                raise RuntimeError(self.status.last_error)

        with self._lock:
            self.reset_state()
            self._stop_event.clear()
            self._pause_event.clear()

            mode_enum = DemoMode.REPLAY if str(mode).upper() == "REPLAY" else DemoMode.LIVE
            run_id = f"DEMO-{int(time.time())}-{preset.lower()}"

            try:
                run_config = _run_config(preset)
            except LookupError as exc:
                raise RuntimeError(str(exc)) from exc
            self.status.state = DemoState.RUNNING.value
            self.status.run_id = run_id
            self.status.preset = preset.lower()
            self.status.room_code = run_config.room_code
            self.status.source_kind = "CAMERA" if run_config.is_live else "FILE"
            self.status.mode = mode_enum.value
            self.debug_overlay = bool(debug_overlay)
            self.status.debug_overlay = self.debug_overlay
            self.status.inference_mode = (
                CapabilityMode.DEGRADED.value if mode_enum == DemoMode.REPLAY else CapabilityMode.ERROR.value
            )
            self.status.capability_health = {
                "pose": "RECORDED" if mode_enum == DemoMode.REPLAY else CapabilityMode.ERROR.value,
                "head_orientation": "RECORDED" if mode_enum == DemoMode.REPLAY else "UNKNOWN",
            }

            # Initialize DB Session record
            session_id = self._init_db_session(
                preset=preset, run_id=run_id, mode=mode_enum.value, session_id=session_id
            )
            self.status.session_id = session_id

            if mode_enum == DemoMode.REPLAY:
                self._thread = threading.Thread(
                    target=self._run_and_close_session,
                    args=(session_id, self._worker_replay, preset, run_id, debug_overlay, show_window, max_frames),
                    daemon=False,
                )
            else:
                self._thread = threading.Thread(
                    target=self._run_and_close_session,
                    args=(session_id, self._worker_live, preset, run_id, debug_overlay, show_window, max_frames, stride, allow_mock),
                    daemon=False,
                )
            self._thread.start()

            return self.status.to_dict()

    def _run_and_close_session(self, session_id: Optional[str], worker: Callable[..., None], *args: Any) -> None:
        """Run one analysis and record how it ended on its exam session."""
        try:
            worker(*args)
        finally:
            with self._lock:
                state = self.status.state
            outcome = {
                DemoState.COMPLETED.value: "COMPLETED",
                DemoState.ERROR.value: "FAILED",
            }.get(state, "STOPPED")
            db = SessionLocal()
            try:
                finish_session(db, session_id, outcome)
            except Exception as exc:
                logger.warning("Could not close exam session %s: %s", session_id, exc)
            finally:
                db.close()

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            if self.status.state == DemoState.RUNNING.value:
                self._pause_event.set()
                self.status.state = DemoState.PAUSED.value
            return self.status.to_dict()

    def resume(self) -> Dict[str, Any]:
        with self._lock:
            if self.status.state == DemoState.PAUSED.value:
                self._pause_event.clear()
                self.status.state = DemoState.RUNNING.value
            return self.status.to_dict()

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._stop_event.set()
            self._pause_event.clear()
            if self.status.state in (DemoState.RUNNING.value, DemoState.PAUSED.value):
                self.status.state = DemoState.STOPPED.value
        if self._thread and self._thread.is_alive() and threading.current_thread() != self._thread:
            self._thread.join(timeout=10.0)
        with self._lock:
            if self._thread and self._thread.is_alive():
                self.status.state = DemoState.ERROR.value
                self.status.last_error = "Demo worker did not terminate within 10 seconds"
            return self.status.to_dict()

    def reset(self) -> Dict[str, Any]:
        self.stop()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._lock:
            self.reset_state()
            return self.status.to_dict()

    def reset_state(self) -> None:
        self.status = DemoStatus(
            behavior_labels=getattr(self, "behavior_labels", False),
            debug_overlay=getattr(self, "debug_overlay", False),
        )
        self.latest_frame = None
        self.latest_raw_frame = None
        self.latest_jpeg = None
        self.emitted_events.clear()
        self.emitted_events_list.clear()
        self.frame_capture_store.clear()

    # -------------------------------------------------------------------------
    # DB Persistence Helpers
    # -------------------------------------------------------------------------

    def _init_db_session(self, preset: str, run_id: str, mode: str, session_id: Optional[str] = None) -> str:
        """Create (or, for a scheduled session, start) the ExamSession of this run."""
        return init_db_session(self, preset, run_id, mode, session_id)

    def _persist_or_update_event(
        self,
        event: ClassroomEvent,
        session_id: Optional[str],
        room_code: str,
        camera_id: str,
        evidence_dir: Path,
    ) -> Dict[str, Any]:
        """Save or update ClassroomEvent in SQLite & return clean dictionary representation."""
        return persist_or_update_event(self, event, session_id, room_code, camera_id, evidence_dir)

    # -------------------------------------------------------------------------
    # WORKER A: LIVE SRS V2 PIPELINE
    # -------------------------------------------------------------------------

    def _worker_live(self, *args: Any) -> None:
        run_live(self, *args)

    # -------------------------------------------------------------------------
    # WORKER B: RECORDED ANALYSIS REPLAY
    # -------------------------------------------------------------------------

    def _worker_replay(self, *args: Any) -> None:
        run_replay(self, *args)
