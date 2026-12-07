"""Rules added to cut false alarms on the three demo classrooms (see scripts/eval_demo_gt.py).

* a person is counted in a seat only when their shoulders are inside its ROI
* people who have not been at their spot for most of the last half minute (teacher,
  invigilator) are passers-by: not an extra person, not a desk mate
* head-pose yaw is not trusted while the head is bent steeply down
* a heads-together incident is raised for both desk mates
"""

from __future__ import annotations

import numpy as np

from classroom_monitor.behavior_pattern_engine import BehaviorPattern, PatternType
from classroom_monitor.models import Detection
from classroom_monitor.observation_extractor import ObservationType, RawObservation
from classroom_monitor.seat_manager import SeatDefinition, SeatManager
from classroom_monitor.seat_risk_tracker import SeatRiskTracker
from classroom_monitor.temporal_episode_engine import EpisodeType, TemporalEpisodeEngine


def _square(x: float, y: float, size: float = 100.0) -> np.ndarray:
    return np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size]], dtype=np.float32)


def _posed(bbox, shoulders=None) -> Detection:
    kps = np.zeros((17, 3), dtype=np.float32)
    if shoulders is not None:
        kps[5] = [*shoulders[0], 0.9]
        kps[6] = [*shoulders[1], 0.9]
    return Detection(class_id=0, class_name="person", confidence=0.9, bbox=bbox, keypoints=kps)


def _one_seat(size: float = 200.0) -> SeatManager:
    mgr = SeatManager(room_id="R")
    mgr.load_seats([SeatDefinition(seat_id="S1", room_id="R", seat_code="S1", polygon=_square(0, 0, size))])
    return mgr


# --- shoulder midpoint decides who sits in the ROI ---------------------------------

def test_head_of_a_neighbour_over_the_roi_is_not_a_second_person():
    mgr = _one_seat()
    student = _posed((40, 40, 140, 190), ((60, 100), (120, 100)))
    # Their torso anchor lands inside the ROI, but the shoulders are above it
    leaning = _posed((60, -90, 160, 60), ((90, -30), (150, -30)))
    mgr.map_detections_to_seats([student, leaning], 0.0)
    occupancy = mgr.occupancies["S1"]
    assert occupancy.person_count == 1
    assert occupancy.assigned_detection is student


def test_two_people_with_shoulders_inside_still_count_as_two():
    mgr = _one_seat()
    a = _posed((10, 40, 100, 190), ((30, 100), (80, 100)))
    b = _posed((100, 40, 190, 190), ((120, 100), (170, 100)))
    mgr.map_detections_to_seats([a, b], 0.0)
    assert mgr.occupancies["S1"].person_count == 2


def test_person_whose_shoulders_are_not_visible_is_not_discounted():
    mgr = _one_seat()
    student = _posed((40, 40, 140, 190), ((60, 100), (120, 100)))
    unseen_shoulders = _posed((100, 60, 190, 190))
    mgr.map_detections_to_seats([student, unseen_shoulders], 0.0)
    assert mgr.occupancies["S1"].person_count == 2


def test_lone_student_with_shoulders_outside_the_roi_still_holds_the_seat():
    # ROIs are drawn by hand; with nobody else to compare with there is no evidence against them
    mgr = _one_seat()
    student = _posed((40, -60, 140, 120), ((60, -20), (120, -20)))
    mgr.map_detections_to_seats([student], 0.0)
    assert mgr.occupancies["S1"].assigned_detection is student


# --- staff: not at the spot for most of the last half minute -----------------------

def test_visitor_standing_at_a_desk_for_a_while_is_not_an_extra_person():
    mgr = _one_seat(400.0)
    student = _posed((40, 40, 140, 200), ((60, 100), (120, 100)))
    for ts in range(0, 20000, 200):
        mgr.map_detections_to_seats([student], float(ts))
    # The teacher stops next to the student for 10 s (a third of the window)
    for ts in range(20000, 30000, 200):
        teacher = _posed((200, 40, 300, 380), ((220, 100), (280, 100)))
        mgr.map_detections_to_seats([student, teacher], float(ts))
        assert mgr.occupancies["S1"].person_count == 1
    assert mgr.occupancies["S1"].passing_by is False


def test_person_who_stays_all_window_is_a_student_not_staff():
    mgr = _one_seat(400.0)
    a = _posed((40, 40, 140, 200), ((60, 100), (120, 100)))
    b = _posed((200, 40, 300, 200), ((220, 100), (280, 100)))
    for ts in range(0, 40000, 200):
        mgr.map_detections_to_seats([a, b], float(ts))
    assert mgr.occupancies["S1"].person_count == 2


def test_seat_whose_only_person_is_passing_is_flagged_as_such():
    mgr = _one_seat(400.0)
    for ts in range(0, 20000, 200):
        mgr.map_detections_to_seats([], float(ts))
    teacher = _posed((200, 40, 300, 380), ((220, 100), (280, 100)))
    mgr.map_detections_to_seats([teacher], 20000.0)
    mgr.map_detections_to_seats([teacher], 21000.0)
    occupancy = mgr.occupancies["S1"]
    assert occupancy.assigned_detection is teacher  # still the seat's person (flicker is common)
    assert occupancy.passing_by is True


# --- head-pose yaw is meaningless while the head is bent down -----------------------

def _head_obs(ts: float, yaw: float, pitch: float):
    meta = {"sample_ts": ts}
    return [
        RawObservation("S1", ts, ObservationType.HEAD_YAW_RELATIVE.value, yaw, metadata=dict(meta)),
        RawObservation("S1", ts, ObservationType.HEAD_PITCH_RELATIVE_DOWN.value, pitch, metadata=dict(meta)),
    ]


def _turn_types(engine, yaw: float, pitch: float):
    types = set()
    for ts in range(0, 4000, 200):
        for ep in engine.process_observations(_head_obs(float(ts), yaw, pitch), float(ts)):
            types.add(ep.episode_type)
    return types


def test_yaw_swing_with_head_bent_down_is_not_a_head_turn():
    engine = TemporalEpisodeEngine(min_persistence_ms=400.0)
    types = _turn_types(engine, yaw=-70.0, pitch=55.0)
    assert EpisodeType.HEAD_TURN_LEFT.value not in types
    assert EpisodeType.HEAD_PITCH_DOWN.value in types  # the posture itself is still reported


def test_same_yaw_with_head_up_is_a_head_turn():
    engine = TemporalEpisodeEngine(min_persistence_ms=400.0)
    assert EpisodeType.HEAD_TURN_LEFT.value in _turn_types(engine, yaw=-70.0, pitch=10.0)


# --- both desk mates are flagged ----------------------------------------------------

def _heads_together(seat: str, other: str, ts: float) -> BehaviorPattern:
    return BehaviorPattern(
        pattern_id=f"{seat}-{ts}", seat_id=seat, pattern_type=PatternType.HEADS_TOGETHER.value,
        start_timestamp_ms=ts - 2000.0, end_timestamp_ms=ts, target_neighbor_id=other,
    )


def test_heads_together_incident_names_the_partner_and_is_mirrored():
    tracker = SeatRiskTracker(room_id="R", incident_merge_window_ms=15000.0)
    event = None
    ts = 1000.0
    while event is None and ts < 60000.0:
        event = tracker.update_seat("A", [], [_heads_together("A", "B", ts)], ts)
        ts += 500.0
    assert event is not None and event.behavior == PatternType.HEADS_TOGETHER.value
    assert event.metadata["partner_seat_id"] == "B"

    mirrored = tracker.mirror_pair_incident(event, "B", ts)
    assert mirrored is not None
    assert mirrored.seat_id == "B" and mirrored.event_id != event.event_id
    assert mirrored.behavior == event.behavior
    assert mirrored.metadata["partner_seat_id"] == "A"
    assert mirrored.metadata["behavior_start_ms"] == event.metadata["behavior_start_ms"]
    # the partner's profile now carries the incident, so it is not raised twice
    assert tracker.mirror_pair_incident(event, "B", ts + 1000.0) is None
    assert tracker.profiles["B"].active_event is mirrored


# --- a student of the next row is not a second person at the desk -----------------

def test_student_behind_the_seats_student_is_not_counted_either_way_round():
    mgr = _one_seat(400.0)
    front = _posed((100, 150, 220, 380), ((120, 250), (200, 250)))   # sw 80, shoulders at y 250
    behind = _posed((60, 60, 190, 240), ((80, 190), (160, 190)))     # shoulders 0.75 sw higher, overlapping
    for ts in range(0, 3000, 200):
        mgr.map_detections_to_seats([front, behind], float(ts))
        assert mgr.occupancies["S1"].person_count == 1
    # whichever of the two the seat followed before, still one person
    mgr.occupancies["S1"].last_primary_bbox = behind.bbox
    mgr.map_detections_to_seats([front, behind], 3200.0)
    assert mgr.occupancies["S1"].person_count == 1


def test_person_on_the_same_shoulder_line_still_counts():
    mgr = _one_seat(400.0)
    a = _posed((40, 150, 160, 380), ((60, 250), (140, 250)))
    b = _posed((200, 160, 320, 380), ((220, 260), (300, 260)))
    mgr.map_detections_to_seats([a, b], 0.0)
    assert mgr.occupancies["S1"].person_count == 2


# --- a glance needs the head to have moved over the shoulders as well -------------

def _turn(ep_type: str, start: float, end: float):
    from classroom_monitor.temporal_episode_engine import EpisodeState, TemporalEpisode
    return TemporalEpisode(episode_id=f"{ep_type}-{start}", seat_id="S1", episode_type=ep_type,
                           start_timestamp_ms=start, end_timestamp_ms=end, state=EpisodeState.ENDED)


def test_head_turn_without_head_offset_is_not_a_glance():
    from classroom_monitor.behavior_pattern_engine import BehaviorPatternEngine
    engine = BehaviorPatternEngine(glance_min_offset_overlap=0.3)
    turns = [_turn(EpisodeType.HEAD_TURN_LEFT.value, 0, 2000), _turn(EpisodeType.HEAD_TURN_LEFT.value, 5000, 7000)]
    offsets = [_turn(EpisodeType.HEAD_OFFSET_LEFT.value, 0, 1800), _turn(EpisodeType.HEAD_OFFSET_LEFT.value, 5000, 6500)]
    assert all(engine._offset_corroborates(t, turns + offsets, EpisodeType.HEAD_OFFSET_LEFT.value, 8000.0) for t in turns)
    assert not any(engine._offset_corroborates(t, turns, EpisodeType.HEAD_OFFSET_LEFT.value, 8000.0) for t in turns)
    other_side = [_turn(EpisodeType.HEAD_OFFSET_RIGHT.value, 0, 2000)]
    assert not engine._offset_corroborates(turns[0], turns + other_side, EpisodeType.HEAD_OFFSET_LEFT.value, 8000.0)


def test_runtime_config_turns_the_glance_corroboration_on():
    from classroom_monitor.config import resolve_runtime_config  # noqa: F401  (old path still works)
    import inspect, classroom_monitor.runtime_config as cfg
    assert '"glance_min_offset_overlap"' in inspect.getsource(cfg)
