"""Runtime parameters of the SRS v2 pipeline (head pose, temporal episodes, patterns, risk).

``resolve_runtime_config`` is the single source of truth the CLI runner and the web runtime use;
``classroom_monitor.config`` still re-exports it for older imports.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from classroom_monitor.config import DEFAULT_CONFIG, ClassroomConfig


def resolve_runtime_config(
    scene_profile: Optional[Any] = None,
    demo_config: Optional[Any] = None,
    base_config: Optional[ClassroomConfig] = None,
) -> Dict[str, Dict[str, Any]]:
    """Resolve single source of truth for runtime execution parameters.

    Precedence: Scene Profile explicit override > DemoVideoConfig / ClassroomConfig > Engine Defaults.
    """
    base = base_config or DEFAULT_CONFIG

    # Extract raw scene overrides if present
    scene_raw = scene_profile.raw_config if (scene_profile and hasattr(scene_profile, "raw_config")) else {}
    scene_thresholds = scene_raw.get("thresholds", {}) if isinstance(scene_raw, dict) else {}

    # 1. Head Pose & HPE
    hpe_hz = getattr(demo_config, "hpe_hz", None) or scene_thresholds.get("hpe_hz", base.head_hpe_hz)
    provider = getattr(demo_config, "head_provider", None) or scene_thresholds.get("head_provider", base.head_provider)
    head_cfg = {
        "provider": provider,
        "hpe_hz": float(hpe_hz),
        "cache_max_age_ms": float(scene_thresholds.get("cache_max_age_ms", base.head_estimate_max_age_ms)),
        "min_crop_size": int(scene_thresholds.get("min_crop_size", base.head_min_crop_size)),
        "min_quality": float(scene_thresholds.get("min_quality", base.head_min_quality)),
        "plausibility_gate": bool(scene_thresholds.get("plausibility_gate", True)),
        "adaptive_baseline": bool(scene_thresholds.get("adaptive_baseline", True)),
        "baseline_window_ms": float(scene_thresholds.get("baseline_window_ms", 60000.0)),
        "baseline_min_samples": int(scene_thresholds.get("baseline_min_samples", 10)),
    }

    # 2. Temporal Episodes
    temp_scene = scene_thresholds.get("temporal", {}) if isinstance(scene_thresholds, dict) else {}
    temporal_cfg = {
        "min_persistence_ms": float(temp_scene.get("min_persistence_ms", 400.0)),
        "release_hysteresis_ms": float(temp_scene.get("release_hysteresis_ms", 350.0)),
        "missing_observation_grace_ms": float(temp_scene.get("missing_observation_grace_ms", 1200.0)),
        "yaw_activation_deg": float(temp_scene.get("yaw_activation_deg", 28.0)),
        "yaw_release_deg": float(temp_scene.get("yaw_release_deg", 16.0)),
        "lean_activation_deg": float(temp_scene.get("lean_activation_deg", 15.0)),
        "lean_release_deg": float(temp_scene.get("lean_release_deg", 8.0)),
        "pitch_down_activation_deg": float(temp_scene.get("pitch_down_activation_deg", 20.0)),
    }

    # 3. Behavior Patterns
    pat_scene = scene_thresholds.get("patterns", {}) if isinstance(scene_thresholds, dict) else {}
    pattern_cfg = {
        "glance_rolling_window_ms": float(pat_scene.get("glance_rolling_window_ms", 25000.0)),
        "min_glance_episodes": int(pat_scene.get("min_glance_episodes", 2)),
        "lean_min_duration_ms": float(pat_scene.get("lean_min_duration_ms", 1000.0)),
        "seat_left_timeout_ms": float(pat_scene.get("seat_left_timeout_ms", 15000.0)),
        "multi_person_dwell_ms": float(pat_scene.get("multi_person_dwell_ms", 2500.0)),
        "below_desk_min_duration_ms": float(pat_scene.get("below_desk_min_duration_ms", 1500.0)),
        "glance_merge_gap_ms": float(pat_scene.get("glance_merge_gap_ms", base.head_merge_gap_ms)),
        # Pipeline runs want a glance corroborated by the head moving over the shoulders
        "glance_min_offset_overlap": float(pat_scene.get("glance_min_offset_overlap", 0.3)),
    }

    # 4. Seat Risk Tracker
    risk_scene = scene_thresholds.get("risk", {}) if isinstance(scene_thresholds, dict) else {}
    risk_cfg = {
        "observe_threshold": float(risk_scene.get("observe_threshold", 30.0)),
        "suspicious_threshold": float(risk_scene.get("suspicious_threshold", 60.0)),
        "flagged_threshold": float(risk_scene.get("flagged_threshold", 80.0)),
        "post_event_reset_score": float(risk_scene.get("post_event_reset_score", 45.0)),
        "decay_rate_per_sec": float(risk_scene.get("decay_rate_per_sec", 2.5)),
        "cooldown_duration_ms": float(risk_scene.get("cooldown_duration_ms", 5000.0)),
        "recidivism_window_ms": float(risk_scene.get("recidivism_window_ms", 15000.0)),
        "incident_merge_window_ms": float(risk_scene.get("incident_merge_window_ms", 15000.0)),
    }

    return {
        "head_pose": head_cfg,
        "temporal": temporal_cfg,
        "patterns": pattern_cfg,
        "risk": risk_cfg,
    }
