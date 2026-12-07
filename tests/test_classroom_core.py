"""Unit tests for Classroom core components.

Covers IoU spatial matching, Kalman box tracking, occlusion coasting, the
evidence video ring buffer, and the two-stage pose detector (head pose and
phone-posture multi-cue).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import pytest

from classroom_monitor.config import ClassroomConfig
from classroom_monitor.detector import (
    PoseClassroomDetector,
    calculate_head_pose_yaw_pitch,
    check_phone_posture_multicue,
)
from classroom_monitor.models import Detection, EventStatus, TrackState, TrackedDetection
from classroom_monitor.spatial_matcher import (
    KalmanBoxTracker,
    SpatialMatcher,
    compute_bbox_iou,
    compute_centroid_distance,
)
from classroom_monitor.video_buffer import EvidenceVideoBuffer


# ==============================================================================
# 1. Spatial Matching & IoU Tests
# ==============================================================================
def test_compute_bbox_iou():
    """Test mathematical accuracy of IoU box overlap."""
    box_a = (0, 0, 100, 100)
    box_b = (50, 0, 150, 100)

    # Overlap is 50x100 = 5000, Total Area is 10000 + 10000 - 5000 = 15000 -> IoU = 0.3333
    iou = compute_bbox_iou(box_a, box_b)
    assert abs(iou - 0.3333) < 0.01

    # Disjoint boxes
    box_c = (200, 200, 300, 300)
    assert compute_bbox_iou(box_a, box_c) == 0.0

    # Identical boxes
    assert compute_bbox_iou(box_a, box_a) == 1.0


def test_spatial_matcher_tracking():
    """Test tracking continuity and track ID assignment."""
    matcher = SpatialMatcher(iou_threshold=0.3, max_missing_frames=5)

    # Frame 0: 2 students
    dets_f0 = [
        Detection(class_id=2, class_name="no cheating", confidence=0.9, bbox=(10, 10, 50, 50), frame_index=0),
        Detection(class_id=2, class_name="no cheating", confidence=0.9, bbox=(100, 100, 150, 150), frame_index=0),
    ]
    tracked_f0 = matcher.update(dets_f0, frame_idx=0)
    assert len(tracked_f0) == 2
    track_ids_f0 = {td.track_id for td in tracked_f0}
    assert track_ids_f0 == {1, 2}

    # Frame 1: slight movement -> tracks should be maintained
    dets_f1 = [
        Detection(class_id=4, class_name="side peeking", confidence=0.85, bbox=(12, 12, 52, 52), frame_index=1),
        Detection(class_id=2, class_name="no cheating", confidence=0.92, bbox=(102, 98, 152, 148), frame_index=1),
    ]
    tracked_f1 = matcher.update(dets_f1, frame_idx=1)
    assert len(tracked_f1) == 2
    track_ids_f1 = {td.track_id for td in tracked_f1}
    assert track_ids_f1 == {1, 2}

    # Frame 2: Student 1 missing, new student 3 appears
    dets_f2 = [
        Detection(class_id=2, class_name="no cheating", confidence=0.9, bbox=(102, 98, 152, 148), frame_index=2),
        Detection(class_id=3, class_name="phone using", confidence=0.95, bbox=(300, 300, 350, 350), frame_index=2),
    ]
    tracked_f2 = matcher.update(dets_f2, frame_idx=2)
    assert len(tracked_f2) == 2
    track_ids_f2 = {td.track_id for td in tracked_f2}
    assert 2 in track_ids_f2
    assert 3 in track_ids_f2







# ==============================================================================
# 6. Kalman Filter 2D Kinematics Tests
# ==============================================================================
def test_kalman_filter_box_kinematics():
    """Verify 2D Kalman Filter correctly predicts motion and updates box state."""
    init_box = (100, 100, 200, 200)
    kf = KalmanBoxTracker(init_box)

    # Predict next state without measurement
    pred_box = kf.predict()
    assert abs(pred_box[0] - 100) <= 2
    assert abs(pred_box[1] - 100) <= 2

    # Feed moving measurements (moving right by 10px per frame)
    for step in range(1, 6):
        new_box = (100 + step * 10, 100, 200 + step * 10, 200)
        kf.predict()
        kf.update(new_box)

    # Kalman filter should predict next position around 160
    final_pred = kf.predict()
    assert final_pred[0] >= 150  # Velocity has been successfully integrated


# ==============================================================================
# 7. Spatial Coasting during Temporary Occlusion (Anti-ID Switch)
# ==============================================================================
def test_spatial_coasting_during_occlusion():
    """Verify that when a proctor walks past and occludes a student for 3 frames,

    the student's track enters coasting mode and resumes with the SAME track ID.
    """
    matcher = SpatialMatcher(
        iou_threshold=0.3,
        max_missing_frames=10,
        max_coasting_frames=8,
        tracker_type="kalman_iou",
    )

    # Frame 0: Student 1 detected
    det0 = [Detection(2, "no cheating", 0.92, (100, 100, 160, 180), 0)]
    t0 = matcher.update(det0, 0)
    assert len(t0) == 1
    assert t0[0].track_id == 1

    # Frames 1, 2, 3: Proctor walks past -> 0 detections
    for f in range(1, 4):
        t_miss = matcher.update([], f)
        assert len(t_miss) == 0
        assert 1 in matcher.tracks
        assert matcher.tracks[1].state == TrackState.COASTING
        assert matcher.tracks[1].missing_frames == f

    # Frame 4: Student 1 reappears at essentially same desk location
    det4 = [Detection(2, "no cheating", 0.90, (102, 101, 162, 181), 4)]
    t4 = matcher.update(det4, 4)
    assert len(t4) == 1
    # Crucial assertion: ID Switch eliminated, Track ID remains 1!
    assert t4[0].track_id == 1
    assert matcher.tracks[1].state == TrackState.CONFIRMED




# ==============================================================================
# 10. Evidence Video Ring Buffer and MP4 Generation
# ==============================================================================
def test_evidence_video_ring_buffer():
    """Verify that EvidenceVideoBuffer captures pre- and post-event frames and produces MP4."""
    with tempfile.TemporaryDirectory() as tmpdir:
        buf = EvidenceVideoBuffer(
            pre_event_seconds=1.0,
            post_event_seconds=1.0,
            fps=10.0,
            output_dir=tmpdir,
        )

        dummy_frame = np.zeros((240, 320, 3), dtype=np.uint8)

        # Ingest 10 pre-event frames
        for f in range(10):
            buf.add_frame(dummy_frame, frame_idx=f, timestamp_ms=f * 100.0)

        # Trigger event at frame 10
        job = buf.trigger_clip(
            event_id="EVT-TEST-001",
            track_id=2,
            behavior="phone using",
            frame_idx=10,
            timestamp_ms=1000.0,
        )

        # Ingest 10 post-event frames -> should trigger video file write
        completed = []
        for f in range(11, 22):
            res = buf.add_frame(dummy_frame, frame_idx=f, timestamp_ms=f * 100.0)
            if res:
                completed.extend(res)

        assert len(completed) >= 1
        saved_path = Path(completed[0].saved_file_path)
        assert saved_path.exists()
        assert saved_path.stat().st_size > 0



# ==============================================================================
# 11. Two-Stage Pose Estimation & Multi-Cue Behavior Tests
# ==============================================================================
def test_head_pose_yaw_pitch_computation():
    """Verify trigonometric calculation of Head Yaw and Head Pitch from 2D keypoints."""
    # Keypoints: 0: Nose, 1: L_Eye, 2: R_Eye, 3: L_Ear, 4: R_Ear, 5: L_Shoulder, 6: R_Shoulder
    # Scenario 1: Straight neutral head facing camera
    kps_neutral = np.zeros((17, 3), dtype=np.float32)
    kps_neutral[0] = [100, 80, 0.9]   # Nose
    kps_neutral[3] = [70, 75, 0.9]    # L Ear
    kps_neutral[4] = [130, 75, 0.9]   # R Ear
    kps_neutral[5] = [60, 150, 0.9]   # L Shoulder
    kps_neutral[6] = [140, 150, 0.9]  # R Shoulder

    yaw_neutral, pitch_neutral = calculate_head_pose_yaw_pitch(kps_neutral)
    assert abs(yaw_neutral) < 5.0  # Straight ahead

    # Scenario 2: Head turned right (Nose shifted towards right ear)
    kps_turned = np.copy(kps_neutral)
    kps_turned[0] = [125, 80, 0.9]  # Nose shifted significantly right
    yaw_turned, _ = calculate_head_pose_yaw_pitch(kps_turned)
    assert yaw_turned > 25.0  # Significant right yaw (side peeking)


def test_phone_posture_multicue_classification():
    """Verify multi-cue fusion distinguishes normal writing from phone cheating posture."""
    kps = np.zeros((17, 3), dtype=np.float32)
    kps[5] = [80, 100, 0.9]   # L Shoulder
    kps[6] = [160, 100, 0.9]  # R Shoulder (width = 80px)

    # Scenario 1: Normal exam writing (hands on table, Y_wrist not deep low, pitch neutral)
    kps[9] = [110, 120, 0.9]  # L Wrist
    kps[10] = [130, 120, 0.9] # R Wrist (dist = 20px, but Y_wrist is high, pitch = 5 deg)
    assert not check_phone_posture_multicue(kps, pitch=5.0, wrist_ratio_threshold=0.28, pitch_threshold=20.0)

    # Scenario 2: Phone cheating (hands low in lap, close together, head pitched down 25 deg)
    kps[9] = [115, 160, 0.9]  # L Wrist low
    kps[10] = [125, 160, 0.9] # R Wrist low (dist = 10px / 80px = 0.125 < 0.28)
    assert check_phone_posture_multicue(kps, pitch=25.0, wrist_ratio_threshold=0.28, pitch_threshold=20.0)


def test_pose_classroom_detector():
    """Verify PoseClassroomDetector initialization and detection pipeline."""
    config_2stage = ClassroomConfig(pipeline_mode="2stage_pose")
    detector_2 = PoseClassroomDetector(config=config_2stage)

    # Mock detection run
    detector_2.allow_mock = True
    detector_2._is_mock = True
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    dets_f0 = detector_2.detect(dummy_frame, frame_index=0)
    assert len(dets_f0) == 3
    assert all(d.class_name == "no cheating" for d in dets_f0)

    # Frame 45 triggers student 2 side peeking
    dets_f45 = detector_2.detect(dummy_frame, frame_index=45)
    assert any(d.class_name == "side peeking" for d in dets_f45)
    assert len(detector_2.detect_cheating_only(dummy_frame, frame_index=45)) >= 1


