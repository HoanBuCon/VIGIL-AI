from __future__ import annotations

from collections import deque

import numpy as np


def mouth_openness(face) -> float:
    if len(face) <= 308:
        return 0.0
    upper = np.array([face[13].x, face[13].y], dtype=np.float32)
    lower = np.array([face[14].x, face[14].y], dtype=np.float32)
    left = np.array([face[78].x, face[78].y], dtype=np.float32)
    right = np.array([face[308].x, face[308].y], dtype=np.float32)
    width = float(np.linalg.norm(right - left))
    if width < 1e-6:
        return 0.0
    return float(np.clip(np.linalg.norm(lower - upper) / width, 0.0, 1.2))


def update_talking(
    history: deque,
    talking_score: float,
    mouth_openness: float,
    timestamp: float,
    enabled: bool = True,
) -> tuple[float, bool]:
    """One talking-score step over the mouth history; returns (new score, is_talking).

    ``history`` is mutated in place, exactly as the analyzer's own deque used to be.
    """
    if not enabled:
        history.clear()
        talking_score *= 0.7
        return talking_score, False
    history.append((timestamp, mouth_openness))
    while history and timestamp - history[0][0] > 2.0:
        history.popleft()
    if len(history) < 10:
        return talking_score, False
    values = np.asarray([value for _, value in history], dtype=np.float32)
    times = np.asarray([item[0] for item in history], dtype=np.float32)
    duration = float(times[-1] - times[0])
    if duration < 0.75:
        return talking_score, False

    # Speech produces repeated open/close articulation. A static open mouth
    # or a yawn normally has at most one cycle and must not trigger this.
    if len(values) >= 5:
        padded = np.pad(values, (1, 1), mode="edge")
        smoothed = np.convolve(
            padded,
            np.asarray([0.2, 0.6, 0.2]),
            mode="valid",
        )
    else:
        smoothed = values
    low_value = float(np.percentile(smoothed, 15))
    high_value = float(np.percentile(smoothed, 85))
    span = high_value - low_value
    raw_low = float(np.percentile(values, 15))
    raw_high = float(np.percentile(values, 85))
    raw_span = raw_high - raw_low
    open_fraction = float(np.mean(values >= 0.075))
    low_gate = low_value + span * 0.34
    high_gate = low_value + span * 0.66
    def rhythm_counts(samples: np.ndarray) -> tuple[int, int]:
        states: list[int] = []
        for value in samples:
            state = -1 if value <= low_gate else (1 if value >= high_gate else 0)
            if state and (not states or state != states[-1]):
                states.append(state)
        close_cycles = sum(
            previous == 1 and current == -1
            for previous, current in zip(states, states[1:])
        )
        return close_cycles, max(0, len(states) - 1)

    close_cycles, transitions = rhythm_counts(smoothed)
    motion = float(np.mean(np.abs(np.diff(smoothed))))
    # The last ~0.75 s, but never fewer than 5 samples: at the Hub's live rate (5-10 fps) a
    # fixed 0.75 s window holds only 3-4 frames and the lips could never count as moving.
    recent_from = min(times[-1] - 0.75, times[max(0, len(times) - 5)])
    recent = smoothed[times >= recent_from]
    recent_span = (
        float(np.percentile(recent, 90) - np.percentile(recent, 10))
        if len(recent) >= 5
        else 0.0
    )
    recent_cycles, recent_transitions = rhythm_counts(recent)
    has_lip_rhythm = (
        raw_high >= 0.075
        and raw_span >= 0.030
        and open_fraction >= 0.12
        and span >= 0.018
        and motion >= 0.005
        and close_cycles >= 1
        and transitions >= 2
        and recent_span >= 0.018
        and recent_cycles >= 1
        and recent_transitions >= 2
    )
    strict_visual_speech = (
        has_lip_rhythm
        and raw_span >= 0.045
        and open_fraction >= 0.22
        and close_cycles >= 3
        and transitions >= 6
    )
    if has_lip_rhythm:
        cycle_score = float(np.clip(close_cycles / 4.0, 0.0, 1.0))
        motion_score = float(np.clip(motion / 0.020, 0.0, 1.0))
        raw_score = 0.62 + cycle_score * 0.23 + motion_score * 0.15
        talking_score = talking_score * 0.52 + raw_score * 0.48
    else:
        # Hold recent articulation briefly so natural pauses between words
        # do not break the debounced audio+lip confirmation.
        talking_score *= 0.93
    is_talking = strict_visual_speech and talking_score >= 0.66
    return talking_score, is_talking
