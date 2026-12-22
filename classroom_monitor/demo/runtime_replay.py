"""REPLAY worker of the Classroom demo runtime: plays a recorded analysis package back in sync."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional, Set

import cv2

from classroom_monitor.contracts import (
    classroom_event_from_replay,
    evidence_basename,
)
from classroom_monitor.demo.paths import replay_package_dir

from classroom_monitor.demo.runtime_state import DemoState, notify_frame, notify_status

logger = logging.getLogger("VigilDemoRuntime")


def run_replay(
    runtime,
    preset: str,
    run_id: str,
    debug_overlay: bool,
    show_window: bool,
    max_frames: Optional[int],
) -> None:
    """Executes smooth recorded analysis replay with timestamp-synchronized events."""
    from classroom_monitor.demo import runtime as rt  # patched names are looked up there

    logger.info("Starting RECORDED ANALYSIS REPLAY for preset '%s' (run_id: %s)...", preset, run_id)
    demo_cfg = rt.get_demo_config(preset)

    # Locate precomputed artifacts
    replay_root = replay_package_dir(preset)
    if not replay_root.exists() or not (replay_root / "result.mp4").exists():
        replay_root = Path(demo_cfg.output_dir)

    result_video = replay_root / "result.mp4"
    events_json = replay_root / "events.json"
    summary_json = replay_root / "demo_summary.json"

    if not result_video.exists():
        with runtime._lock:
            runtime.status.state = DemoState.ERROR.value
            runtime.status.last_error = f"Replay video not found: {result_video}. Run LIVE mode first to generate artifacts."
        return

    # Load precomputed events
    raw_events_data = []
    if events_json.exists():
        try:
            with open(events_json, "r", encoding="utf-8") as f:
                raw_events_data = json.load(f)
        except Exception as exc:
            logger.warning("Could not parse events.json: %s", exc)

    cap = cv2.VideoCapture(str(result_video))
    if not cap.isOpened():
        with runtime._lock:
            runtime.status.state = DemoState.ERROR.value
            runtime.status.last_error = f"Cannot open replay video: {result_video}"
        return

    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or demo_cfg.fps or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames and max_frames < total_frames:
        total_frames = max_frames

    frame_duration_sec = 1.0 / fps if fps > 0 else 0.033

    with runtime._lock:
        runtime.status.total_frames = total_frames
        runtime.status.source_fps = fps
        runtime.status.video_duration_ms = (total_frames / fps) * 1000.0
        runtime.status.processing_fps = fps
        runtime.status.realtime_factor = 1.0

    # Sort events by trigger timestamp
    sorted_events = sorted(raw_events_data, key=lambda e: float(e.get("timestamp_ms") or e.get("start_timestamp_ms", 0.0)))
    emitted_event_ids: Set[str] = set()

    frame_idx = 0
    source_ts_ms = 0.0
    start_playback_time = time.time()

    try:
        while not runtime._stop_event.is_set():
            if runtime._pause_event.is_set():
                time.sleep(0.1)
                continue

            t_frame_start = time.time()
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if max_frames and frame_idx > max_frames:
                break

            # Same clock as the CLI runner: the first frame is t=0.
            source_ts_ms = ((frame_idx - 1) / fps) * 1000.0

            # Check and emit events synchronized with timestamp
            for ev in sorted_events:
                ev_id = ev.get("event_id") or ev.get("id")
                ev_ts = float(ev.get("timestamp_ms") or ev.get("start_timestamp_ms", 0.0))
                if ev_id not in emitted_event_ids and source_ts_ms >= ev_ts:
                    emitted_event_ids.add(ev_id)
                    replay_event = classroom_event_from_replay(ev)
                    # Resolve media against the replay package instead of
                    # trusting a stale absolute path from an older run.
                    snap_name = evidence_basename(replay_event.evidence_path)
                    vid_name = evidence_basename(replay_event.evidence_video_path)
                    if snap_name:
                        candidate = replay_root / "evidence" / snap_name
                        replay_event.evidence_path = str(candidate if candidate.exists() else replay_event.evidence_path)
                    if vid_name:
                        candidate = replay_root / "evidence" / vid_name
                        replay_event.evidence_video_path = str(candidate if candidate.exists() else replay_event.evidence_video_path)

                    # A replay incident is durable before it is visible or
                    # reviewable.  The adapter handles current and legacy
                    # artifact field names without mutating ClassroomEvent.
                    ev_dict = runtime._persist_or_update_event(
                        event=replay_event,
                        session_id=runtime.status.session_id,
                        room_code=demo_cfg.room_code,
                        camera_id=demo_cfg.camera_id,
                        evidence_dir=replay_root / "evidence",
                    )
                    runtime.add_or_update_event(replay_event, ev_dict)

            # Encode Frame
            _, jpeg_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            jpeg_bytes = jpeg_buf.tobytes()

            with runtime._lock:
                runtime.latest_frame = frame
                runtime.latest_raw_frame = frame.copy()
                runtime.latest_jpeg = jpeg_bytes
                runtime.status.frame_index = frame_idx
                runtime.status.source_timestamp_ms = source_ts_ms
                runtime.status.processing_fps = fps
                runtime.status.realtime_factor = 1.0

            metrics_telemetry = {
                "source_fps": fps,
                "processing_fps": fps,
                "realtime_factor": 1.0,
                "total_frames": total_frames,
                "total_events_count": len(runtime.emitted_events_list),
                "active_review_incidents": len(runtime.emitted_events_list),
            }

            notify_frame(runtime, frame, frame, frame_idx, source_ts_ms, metrics_telemetry)

            notify_status(runtime)

            if show_window:
                cv2.imshow(f"VIGIL AI REPLAY - {preset.upper()}", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # Maintain realistic playback rate
            elapsed = time.time() - t_frame_start
            sleep_time = max(0.001, frame_duration_sec - elapsed)
            time.sleep(sleep_time)

        cap.release()
        if show_window:
            cv2.destroyAllWindows()

        with runtime._lock:
            runtime.status.state = (
                DemoState.STOPPED.value if runtime._stop_event.is_set() else DemoState.COMPLETED.value
            )
        logger.info("RECORDED ANALYSIS REPLAY completed for run_id: %s", run_id)

    except Exception as exc:
        logger.error("Error in REPLAY demo runtime: %s", exc, exc_info=True)
        with runtime._lock:
            runtime.status.state = DemoState.ERROR.value
            runtime.status.last_error = str(exc)
