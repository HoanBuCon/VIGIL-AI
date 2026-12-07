"""LIVE worker of the Classroom demo runtime: camera or video file through the SRS v2 pipeline."""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections import deque
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from classroom_monitor.behavior_pattern_engine import BehaviorPattern
from classroom_monitor.runtime_config import resolve_runtime_config
from classroom_monitor.contracts import (
    CapabilityMode,
)
from classroom_monitor.camera_source import LiveFrameReader, redact
from classroom_monitor.demo.frame_step import analyse_frame, record_incident
from classroom_monitor.demo.seat_timeline import SeatTimelineRecorder
from classroom_monitor.demo.paths import demo_runs_root, purge_replay_package, replay_package_dir
from classroom_monitor.demo.seating import build_scene_seating
from classroom_monitor.models import ClassroomEvent
from classroom_monitor.video_io import AsyncVideoWriter, FrameReader, RealtimePacer, StageTimer
from classroom_monitor.pipeline import SRSv2Pipeline
from classroom_monitor.seat_manager import SeatState
from classroom_monitor.seat_risk_tracker import RiskState
from classroom_monitor.temporal_episode_engine import TemporalEpisode
from classroom_monitor.video_buffer import EvidenceVideoBuffer
from storage.analysis_trace import CLASSROOM_TRACE_FILE, TraceWriter, classroom_record

from classroom_monitor.demo.runtime_state import DemoMode, DemoState, notify_frame, notify_status

logger = logging.getLogger("VigilDemoRuntime")

CAMERA_CONNECT_TIMEOUT_S = 15.0  # a room camera that sends nothing for this long refuses the start


def run_live(
    runtime,
    preset: str,
    run_id: str,
    debug_overlay: bool,
    show_window: bool,
    max_frames: Optional[int],
    stride: Optional[int],
    allow_mock: bool,
) -> None:
    """Executes full live SRS v2 inference pipeline."""
    from classroom_monitor.demo import runtime as rt  # patched names are looked up there

    logger.info("Starting SRS v2 LIVE analysis worker for preset '%s' (run_id: %s)...", preset, run_id)
    config = rt._run_config(preset)
    config.debug_overlay = debug_overlay
    config.show_window = show_window
    if max_frames is not None:
        config.max_frames = max_frames

    # Output isolation directory
    out_p = demo_runs_root() / run_id
    out_p.mkdir(parents=True, exist_ok=True)
    evidence_dir = out_p / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)

    # A room camera (stream or device) is read live until the run is stopped; a video file
    # is read to its end. Both give the loop frames with their moment (source_ts_ms).
    live_reader: Optional[LiveFrameReader] = None
    if config.is_live:
        cap = None
        live_reader = LiveFrameReader(config.capture_source)
        with runtime._lock:
            runtime.status.source_status = live_reader.status
        if not live_reader.wait_first_frame(CAMERA_CONNECT_TIMEOUT_S):
            live_reader.stop()
            with runtime._lock:
                runtime.status.state = DemoState.ERROR.value
                runtime.status.last_error = (f"Cannot connect to the camera of {config.room_code} "
                                          f"({redact(config.capture_source)}) within {CAMERA_CONNECT_TIMEOUT_S:.0f} s")
            return
        orig_w, orig_h = live_reader.width, live_reader.height
        fps = live_reader.fps or 25.0
        total_frames = 0  # no end: until the proctor stops
    else:
        cap = cv2.VideoCapture(str(config.video_path))
        if not cap.isOpened():
            with runtime._lock:
                runtime.status.state = DemoState.ERROR.value
                runtime.status.last_error = f"Cannot open video: {config.video_path}"
            return

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if config.max_frames and config.max_frames < total_frames:
            total_frames = config.max_frames

    def release_source() -> None:
        if live_reader is not None:
            live_reader.stop()
        if cap is not None:
            cap.release()

    # No fixed rate: analyse as many frames as this machine can while staying live (frames
    # already late are skipped, see RealtimePacer).  An explicit stride is used as given.
    auto_rate = not stride
    config.stride = 1 if auto_rate else int(stride)
    with runtime._lock:
        runtime.status.stride = None if auto_rate else config.stride
        runtime.status.skipped_frames = 0
        runtime.status.total_frames = total_frames
        runtime.status.source_fps = fps
        runtime.status.video_duration_ms = (total_frames / fps) * 1000.0 if fps > 0 else 0.0

    # Seat polygons and context from ONE calibration source (shared with the CLI runner)
    try:
        seating = build_scene_seating(config)
    except Exception as exc:
        logger.error("LIVE start refused: %s", exc)
        release_source()
        with runtime._lock:
            runtime.status.state = DemoState.ERROR.value
            runtime.status.last_error = f"Seat calibration error: {exc}"
        return
    scene_profile = None  # thresholds use engine defaults; seats come from the web calibration
    seat_graph = seating.seat_graph
    seat_mgr = rt.SeatManager(room_id=config.room_code, camera_id=config.camera_id)
    seat_mgr.load_seats(seating.seat_defs)

    runtime_cfg = resolve_runtime_config(scene_profile=scene_profile, demo_config=config)
    (out_p / "effective_runtime_config.json").write_text(
        json.dumps(runtime_cfg, indent=2),
        encoding="utf-8",
    )

    if runtime._stop_event.is_set():
        return

    # Initialize AI Models & Engines
    try:
        detector = rt.pose_detector_for(config, allow_mock=allow_mock)
        detector.ensure_available()
    except Exception as exc:
        logger.error("LIVE start refused: %s", exc)
        release_source()
        with runtime._lock:
            runtime.status.state = DemoState.ERROR.value
            runtime.status.inference_mode = CapabilityMode.ERROR.value
            runtime.status.capability_health["pose"] = CapabilityMode.ERROR.value
            runtime.status.last_error = str(exc)
        return
    with runtime._lock:
        runtime.status.inference_mode = detector.inference_mode
        runtime.status.capability_health.update(detector.capability_health)
    if runtime._stop_event.is_set():
        return
    head_provider_inst = rt.create_head_pose_provider(config.head_provider)
    hpe_ready = not (
        config.head_provider.lower().replace("-", "_") in ("sixdrepnet", "6drepnet", "sixd")
        and getattr(head_provider_inst.__class__, "_shared_model", None) is None
    )
    with runtime._lock:
        runtime.status.capability_health["head_orientation"] = (
            CapabilityMode.REAL.value if hpe_ready else CapabilityMode.DEGRADED.value
        )
    if runtime._stop_event.is_set():
        return
    obs_extractor = rt.ObservationExtractor(head_pose_provider=head_provider_inst)
    episode_engine = rt.TemporalEpisodeEngine(**runtime_cfg["temporal"])
    pattern_engine = rt.BehaviorPatternEngine(seat_graph=seat_graph, **runtime_cfg["patterns"])
    risk_tracker = rt.SeatRiskTracker(room_id=config.room_code, camera_id=config.camera_id, **runtime_cfg["risk"])
    timeline = SeatTimelineRecorder()
    trace = TraceWriter(out_p / CLASSROOM_TRACE_FILE)  # person boxes per frame, for the Review debug overlay
    pipeline = SRSv2Pipeline(
        config=config,
        runtime_config=runtime_cfg,
        seat_graph=seat_graph,
        seat_manager=seat_mgr,
        detector=detector,
        head_provider=head_provider_inst,
        observation_extractor=obs_extractor,
        episode_engine=episode_engine,
        pattern_engine=pattern_engine,
        risk_tracker=risk_tracker,
    )
    (out_p / "run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "mode": DemoMode.LIVE.value,
                "inference_mode": detector.inference_mode,
                "capability_health": pipeline.capability_health,
                "model": str(detector.model_path),
                "provider": config.head_provider,
                "seat_calibration": seating.describe(),
                "config": runtime_cfg,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    evidence_buffer = EvidenceVideoBuffer(
        pre_event_seconds=5.0,
        post_event_seconds=5.0,
        fps=fps,
        output_dir=evidence_dir,
        async_write=True,
    )
    renderer = rt.DemoHUDOverlayRenderer(debug_overlay=debug_overlay)

    # Video writer for result.mp4
    result_video_path = out_p / "result.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    # Encoded on its own thread: the loop only queues the annotated frame
    # Auto rate: the last annotated frame fills in for skipped ones, so result.mp4 keeps the
    # camera's timing; a fixed stride writes one frame per analysed frame at fps / stride.
    out_writer = AsyncVideoWriter(cv2.VideoWriter(str(result_video_path), fourcc, fps / config.stride, (orig_w, orig_h)))
    pacer = RealtimePacer(fps)
    last_written_idx = 0
    last_read_idx = 0
    last_annotated = None

    all_episodes: List[TemporalEpisode] = []
    all_events: List[ClassroomEvent] = []
    all_patterns: List[BehaviorPattern] = []
    evidence_jobs: Dict[str, Any] = {}
    events_by_id: Dict[str, ClassroomEvent] = {}
    evidence_published: set = set()

    def publish_evidence(event: ClassroomEvent, job: Any) -> None:
        """Report the clip's final state so reviewers can open it."""
        event.metadata["evidence_status"] = job.status
        if job.error_message:
            event.metadata["evidence_error"] = job.error_message
        refreshed = runtime._persist_or_update_event(
            event=event,
            session_id=runtime.status.session_id,
            room_code=config.room_code,
            camera_id=config.camera_id,
            evidence_dir=evidence_dir,
        )
        runtime.add_or_update_event(event, refreshed)
        evidence_published.add(event.event_id)

    frame_idx = 0
    processed_count = 0
    start_wall_time = time.time()
    rolling_fps_deque = deque(maxlen=30)
    last_frame_time = time.time()
    source_ts_ms = 0.0
    # decodes the next frames while the GPU works on this one (a camera has its own reader)
    reader = FrameReader(cap) if cap is not None else None
    live_t0: Optional[float] = None
    stages = StageTimer()

    try:
        while not runtime._stop_event.is_set():
            if runtime._pause_event.is_set():
                pacer.pause()
                time.sleep(0.1)
                continue
            pacer.resume()

            t_stage = time.perf_counter()
            if live_reader is not None:
                ret, frame, captured_at = live_reader.read(timeout=0.5)
                with runtime._lock:
                    runtime.status.source_status = live_reader.status
                if not ret:
                    continue  # reconnecting, or no frame yet: wait for the camera (or a stop)
            else:
                ret, frame = reader.read()
                if not ret:
                    break
            stages.add("decode_wait", t_stage)

            frame_idx += 1
            if config.max_frames and frame_idx > config.max_frames:
                break
            last_read_idx = frame_idx
            if live_reader is not None:
                # A camera: the moment the frame was captured (its advertised rate is not reliable)
                live_t0 = captured_at if live_t0 is None else live_t0
                source_ts_ms = (captured_at - live_t0) * 1000.0
            else:
                # Same clock as the CLI runner: the first frame is t=0.
                source_ts_ms = ((frame_idx - 1) / fps) * 1000.0
            # Every frame goes into the evidence buffer, analysed or not: clips keep the
            # camera's frame rate (they used to play fast when frames were skipped)
            t_stage = time.perf_counter()
            evidence_buffer.add_frame(frame, frame_idx=frame_idx, timestamp_ms=source_ts_ms)
            stages.add("evidence_buffer", t_stage)

            if config.stride > 1 and (frame_idx % config.stride) != 0:
                continue
            if auto_rate and not pacer.should_analyse(source_ts_ms):
                continue

            processed_count += 1
            now = time.time()
            dt = max(0.001, now - last_frame_time)
            last_frame_time = now
            rolling_fps_deque.append(1.0 / dt)
            curr_fps = float(np.mean(rolling_fps_deque))

            frame_result = analyse_frame(pipeline, pacer, frame, frame_idx, source_ts_ms)
            realtime = pacer.realtime_factor() or (curr_fps * config.stride / fps if fps > 0 else 1.0)
            for stage_name, stage_ms in frame_result.timings_ms.items():
                stages.put(stage_name, stage_ms)
            t_stage = time.perf_counter()
            detections = frame_result.detections
            unmapped_dets = frame_result.roaming_detections
            active_episodes_frame = frame_result.active_episodes
            patterns_frame = frame_result.patterns
            occupied_seats = [occ for occ in seat_mgr.occupancies.values() if occ.state == SeatState.OCCUPIED]
            all_patterns.extend(patterns_frame)
            traced = list(detections or [])
            traced += [d for d in (unmapped_dets or []) if all(d is not o for o in traced)]
            trace.write(classroom_record(source_ts_ms, traced, seat_mgr.occupancies))

            for event in frame_result.incidents:
                events_by_id[event.event_id] = event
                clip_job = record_incident(
                    event,
                    all_events=all_events,
                    evidence_buffer=evidence_buffer,
                    evidence_dir=evidence_dir,
                    frame=frame,
                    frame_idx=frame_idx,
                    timestamp_ms=source_ts_ms,
                    save_evidence=config.save_evidence,
                    prefer_event_frame=True,
                    require_written=True,
                )
                if clip_job is not None:
                    event.evidence_video_path = str(clip_job.output_path)
                    # Source time of the clip's first frame: the debug overlay lines the trace up with it
                    event.metadata["clip_start_ms"] = (
                        clip_job.pre_frames[0].timestamp_ms if clip_job.pre_frames else source_ts_ms)
                    evidence_jobs[event.event_id] = clip_job

                ev_dict = runtime._persist_or_update_event(
                    event=event,
                    session_id=runtime.status.session_id,
                    room_code=config.room_code,
                    camera_id=config.camera_id,
                    evidence_dir=evidence_dir,
                )
                runtime.add_or_update_event(event, ev_dict)

            # Clips are written in the background ~5 s after the incident;
            # publish each one as soon as it is on disk, not only at the end.
            for event_id, job in evidence_jobs.items():
                if event_id not in evidence_published and job.status != "PENDING":
                    publish_evidence(events_by_id[event_id], job)

            timeline.observe(source_ts_ms, {code: prof.risk_score for code, prof in risk_tracker.profiles.items()})
            stages.add("incidents_db", t_stage)

            # 5. Render Output Frame
            active_seats_state = {}
            for s_code, prof in risk_tracker.profiles.items():
                active_seats_state[s_code] = {
                    "risk_score": prof.risk_score,
                    "state": prof.current_state,
                    "active_episodes": [ep.episode_type for ep in active_episodes_frame if ep.seat_id == s_code],
                    "active_incident": prof.active_incident,
                }

            metrics_telemetry = {
                "source_fps": fps,
                "processing_fps": curr_fps,
                "realtime_factor": realtime,
                "total_frames": total_frames,
                "active_episodes_count": len(active_episodes_frame),
                "active_patterns_count": len(patterns_frame),
                "total_events_count": len(runtime.emitted_events_list),
                "active_review_incidents": sum(1 for p in risk_tracker.profiles.values() if p.active_incident is not None),
            }

            renderer.behavior_labels = runtime.behavior_labels
            renderer.debug_overlay = runtime.debug_overlay
            t_stage = time.perf_counter()
            annotated_frame = renderer.render_frame(
                frame=frame,
                frame_idx=frame_idx,
                timestamp_ms=source_ts_ms,
                fps=curr_fps,
                room_code=config.room_code,
                camera_id=config.camera_id,
                seat_mgr=seat_mgr,
                seat_graph=seat_graph,
                risk_tracker=risk_tracker,
                active_episodes=active_episodes_frame,
                recent_events=all_events,
                raw_observations=frame_result.observations,
                detections=detections,
                roaming_detections=unmapped_dets,
                head_unreliable_seats=frame_result.head_unreliable_seats,
                runtime_metrics=metrics_telemetry,
            )
            if detector.inference_mode == CapabilityMode.MOCK.value:
                cv2.putText(
                    annotated_frame,
                    "MOCK / SIMULATION - NOT REAL INFERENCE",
                    (24, 48),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    3,
                    cv2.LINE_AA,
                )

            stages.add("render", t_stage)
            t_stage = time.perf_counter()
            for _ in range(max(1, frame_idx - last_written_idx) if auto_rate else 1):
                out_writer.write(annotated_frame)
            last_written_idx = frame_idx
            last_annotated = annotated_frame
            stages.add("video_writer_wait", t_stage)
            t_stage = time.perf_counter()
            _, jpeg_buf = cv2.imencode(".jpg", annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            jpeg_bytes = jpeg_buf.tobytes()
            stages.add("stream_jpeg", t_stage)

            with runtime._lock:
                runtime.latest_frame = annotated_frame
                runtime.latest_raw_frame = frame.copy()
                runtime.latest_jpeg = jpeg_bytes
                runtime.status.frame_index = frame_idx
                runtime.status.source_timestamp_ms = source_ts_ms
                runtime.status.processing_fps = curr_fps
                runtime.status.realtime_factor = realtime
                runtime.status.skipped_frames = pacer.skipped
                runtime.status.occupied_seats = len(occupied_seats)
                runtime.status.suspicious_seats = sum(
                    1 for p in risk_tracker.profiles.values() if p.current_state in (RiskState.SUSPICIOUS.value, RiskState.FLAGGED_FOR_REVIEW.value)
                )
                runtime.status.active_review_incidents = metrics_telemetry["active_review_incidents"]
                runtime.status.stage_ms = stages.averages()

            notify_frame(runtime, annotated_frame, frame, frame_idx, source_ts_ms, metrics_telemetry)

            notify_status(runtime)

            if show_window:
                cv2.imshow(f"VIGIL AI LIVE - {config.name.upper()}", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        # Stream Flush at EOF
        logger.info("Flushing final episodes and evidence at EOF (ts=%.1fms)...", source_ts_ms)
        flushed_episodes = pipeline.flush(timestamp_ms=source_ts_ms)
        all_episodes.extend(episode_engine.completed_episodes)
        evidence_buffer.flush_all()
        for completed_event in all_events:
            job = evidence_jobs.get(completed_event.event_id)
            if job is not None:
                publish_evidence(completed_event, job)
        if reader is not None:
            reader.stop()
        if auto_rate and last_annotated is not None:  # frames after the last analysed one
            for _ in range(last_read_idx - last_written_idx):
                out_writer.write(last_annotated)
        out_writer.release()
        release_source()
        if show_window:
            cv2.destroyAllWindows()

        # Export Final Demo Artifacts
        scene_meta = {
            "scene_id": config.name,
            "room_code": config.room_code,
            "camera_id": config.camera_id,
            "video_file": redact(config.capture_source),
            "duration_sec": source_ts_ms / 1000.0,
            "fps": fps,
            "total_seats": len(seat_mgr.seats),
            "occupied_seats": sum(1 for occ in seat_mgr.occupancies.values() if occ.state == SeatState.OCCUPIED),
        }

        runtime_stats = {
            "total_frames": processed_count,
            "wall_time_sec": time.time() - start_wall_time,
            "overall_fps": processed_count / max(0.001, time.time() - start_wall_time),
            "realtime_factor": (source_ts_ms / 1000.0) / max(0.001, time.time() - start_wall_time),
            "inference_mode": detector.inference_mode,
            "capability_health": detector.capability_health | {
                "head_orientation": runtime.status.capability_health.get("head_orientation", "UNKNOWN")
            },
        }

        rt.export_demo_artifacts(
            output_dir=out_p,
            episodes=all_episodes,
            events=all_events,
            patterns=all_patterns,
            risk_tracker=risk_tracker,
            scene_metadata=scene_meta,
            runtime_stats=runtime_stats,
        )
        trace.close()
        try:
            timeline.write(out_p)
        except OSError as exc:
            logger.warning("Could not write the seat timeline: %s", exc)

        # Publish to the canonical replay package only for a complete,
        # uninterrupted run; a stopped or frame-limited run must never
        # replace the package REPLAY mode plays back.
        # A camera room has no replay package: its runs are the exam itself
        run_complete = not runtime._stop_event.is_set() and not config.max_frames and not config.is_live
        if run_complete:
            replay_dst = replay_package_dir(preset)
            replay_dst.mkdir(parents=True, exist_ok=True)
            purge_replay_package(replay_dst)
            for f in out_p.glob("*"):
                if f.is_file():
                    shutil.copy2(f, replay_dst / f.name)
            if evidence_dir.exists():
                rep_evi = replay_dst / "evidence"
                rep_evi.mkdir(parents=True, exist_ok=True)
                for ef in evidence_dir.glob("*"):
                    if ef.is_file():
                        shutil.copy2(ef, rep_evi / ef.name)
        else:
            logger.info("Run %s is partial; replay package for '%s' left unchanged", run_id, preset)

        with runtime._lock:
            runtime.status.state = (
                DemoState.STOPPED.value if runtime._stop_event.is_set() else DemoState.COMPLETED.value
            )
        logger.info("SRS v2 LIVE analysis completed for run_id: %s", run_id)

    except Exception as exc:
        logger.error("Error in LIVE demo runtime: %s", exc, exc_info=True)
        with runtime._lock:
            runtime.status.state = DemoState.ERROR.value
            runtime.status.last_error = str(exc)
