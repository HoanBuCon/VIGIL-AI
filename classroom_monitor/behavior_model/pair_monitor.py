"""Sustained desk-mate lean from the pair model, as ``HEADS_TOGETHER`` patterns for the risk tracker.

``PairScorer`` gives a probability per desk-mate pair every half second.  A single window is not an
incident: a pair is *active* once its score stayed at or above the threshold for ``sustain_windows``
consecutive windows (3 s by default) and stays active until it fell below ``release_ratio`` of the
threshold for ``release_windows`` windows (hysteresis).  While active, one pattern per seat of the pair is
produced every ``repeat_ms``, exactly as the rule-based ``HeadsTogetherMonitor`` does, so the seat risk tracker
accumulates, merges and mirrors them like any other heads-together evidence.

Where the rules already raised heads-together for the same pair (``rule_pairs``) within ``rule_quiet_ms``
the model stays quiet: one behaviour, one incident.

Frames come at any rate, and a LIVE run skips frames to keep up (gaps of 33 ms to 1 s): the monitor puts them on a
regular grid of ``FPS`` (10 per second, the rate the model was trained at) by interpolating the keypoints of
neighbouring analysed frames, so a window always spans 3 s of video, whatever was analysed.  A gap longer than
``max_gap_ms`` starts the buffers over.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from classroom_monitor.behavior_model.pair_scorer import DEFAULT_CHECKPOINT, PairScorer
from classroom_monitor.behavior_model.skeleton import FPS
from classroom_monitor.behavior_model.view import CONF_MIN
from classroom_monitor.behavior_pattern_engine import BehaviorPattern, PatternType

logger = logging.getLogger(__name__)
Pair = Tuple[str, str]


@dataclass
class _PairState:
    run: int = 0  # consecutive windows at or above the threshold (before activation)
    low: int = 0  # consecutive windows below the release level (while active)
    first_ms: float = 0.0  # start of the current run
    active: bool = False
    last_emit_ms: float = -1e18
    emitted: int = 0
    mean_score: float = 0.0
    last_score_ms: float = 0.0  # last window that had a score (seats flicker in and out of OCCUPIED)


# Score at which a window counts.  The checkpoint stores 0.953 (2% false alarms on held-out rooms 01+02); the real
# room-03 pairs score 0.89-0.97 and the demo rooms' negatives stay below 0.56, so the demo works from 0.85, where the
# 3 s of consecutive windows (not the single window) does the filtering.  Demo-tuned: raise it for other rooms.
DEMO_THRESHOLD = 0.85


def checkpoint_available(checkpoint: Union[Path, str] = DEFAULT_CHECKPOINT) -> bool:
    return Path(checkpoint).is_file()


class PairLeanMonitor:
    """Turns pair-model scores into sustained ``HEADS_TOGETHER`` patterns."""

    def __init__(self, pairs: Sequence[Pair], checkpoint: Union[Path, str] = DEFAULT_CHECKPOINT, device: Optional[str] = None,
                 threshold: Optional[float] = None, sustain_windows: int = 6, release_ratio: float = 0.8, release_windows: int = 2,
                 repeat_ms: float = 1500.0, rule_quiet_ms: float = 3000.0, max_gap_ms: float = 2000.0, missing_tolerance_ms: float = 5000.0, scorer: Optional[PairScorer] = None) -> None:
        self.scorer = scorer or PairScorer(pairs, checkpoint, device=device)
        self.pairs = [tuple(p) for p in pairs]
        self.threshold = float(threshold if threshold is not None else DEMO_THRESHOLD)
        self.sustain_windows, self.release_windows = int(sustain_windows), int(release_windows)
        self.release_level = float(release_ratio) * self.threshold
        self.repeat_ms, self.rule_quiet_ms = float(repeat_ms), float(rule_quiet_ms)
        self.sample_ms = 1000.0 / FPS
        self.states: Dict[Pair, _PairState] = {p: _PairState() for p in self.pairs}
        self.rule_seen: Dict[FrozenSet[str], float] = {}
        self.max_gap_ms, self.missing_tolerance_ms = float(max_gap_ms), float(missing_tolerance_ms)
        self._prev: Optional[Tuple[float, Mapping[str, Optional[np.ndarray]]]] = None  # last analysed frame
        self._next_tick: float = 0.0
        self.last_scores: Dict[Pair, float] = {}

    def update(self, observations: Mapping[str, Optional[np.ndarray]], timestamp_ms: float,
               rule_pairs: Iterable[Sequence[str]] = ()) -> List[BehaviorPattern]:
        """One analysed frame: ``{seat: COCO keypoints [17, 3] or None}``; returns the patterns due now."""
        for pair in rule_pairs:
            self.rule_seen[frozenset(pair)] = timestamp_ms
        prev = self._prev
        if prev is not None and timestamp_ms <= prev[0]:
            return []
        self._prev = (timestamp_ms, observations)
        if prev is None or timestamp_ms - prev[0] > self.max_gap_ms:
            if prev is not None:
                self.reset()  # the camera was away: the old frames are not part of this window
            self._next_tick = timestamp_ms + self.sample_ms
            return self._tick(observations, timestamp_ms)
        out: List[BehaviorPattern] = []
        while self._next_tick <= timestamp_ms + 1e-6:
            alpha = (self._next_tick - prev[0]) / (timestamp_ms - prev[0])
            out.extend(self._tick(self._blend(prev[1], observations, alpha), self._next_tick))
            self._next_tick += self.sample_ms
        return out

    def reset(self) -> None:
        """Forget the buffers (a long gap, or a new run)."""
        self.scorer.reset()
        self.states = {p: _PairState() for p in self.pairs}

    @staticmethod
    def _blend(a: Mapping[str, Optional[np.ndarray]], b: Mapping[str, Optional[np.ndarray]], alpha: float) -> Dict[str, Optional[np.ndarray]]:
        """Keypoints between two analysed frames: linear where a joint is present in both, else the nearer frame's."""
        out: Dict[str, Optional[np.ndarray]] = {}
        for seat in set(a) | set(b):
            ka, kb = a.get(seat), b.get(seat)
            near = ka if alpha < 0.5 else kb
            if ka is None or kb is None:
                out[seat] = near
                continue
            ka, kb = np.asarray(ka, np.float32), np.asarray(kb, np.float32)
            both = (ka[:, 2] >= CONF_MIN) & (kb[:, 2] >= CONF_MIN)
            out[seat] = np.where(both[:, None], ka + alpha * (kb - ka), np.asarray(near, np.float32))
        return out

    def _tick(self, frame: Mapping[str, Optional[np.ndarray]], timestamp_ms: float) -> List[BehaviorPattern]:
        scores = self.scorer.update(frame)
        if scores is None:
            return []
        self.last_scores = scores
        out: List[BehaviorPattern] = []
        for pair in self.pairs:
            out.extend(self._step(pair, scores.get(pair), timestamp_ms))
        return out

    def _step(self, pair: Pair, score: Optional[float], timestamp_ms: float) -> List[BehaviorPattern]:
        st = self.states[pair]
        if score is None:
            # No window (a seat left OCCUPIED for a moment): the run waits, it is lost only after ``missing_tolerance_ms``
            if (st.run or st.active) and timestamp_ms - st.last_score_ms > self.missing_tolerance_ms:
                self.states[pair] = _PairState()
            return []
        st.last_score_ms = timestamp_ms
        on = score is not None and score >= self.threshold
        if not st.active:
            if on:
                if st.run == 0:
                    st.first_ms = timestamp_ms
                    st.mean_score = 0.0
                st.run += 1
                st.mean_score += (float(score) - st.mean_score) / st.run
                if st.run < self.sustain_windows:
                    return []
                st.active, st.low, st.emitted, st.last_emit_ms = True, 0, 0, -1e18
            else:
                st.run = 0
                return []
        else:
            if score < self.release_level:
                st.low += 1
                if st.low >= self.release_windows:
                    self.states[pair] = _PairState()
                    return []
            else:
                st.low = 0
                st.mean_score = 0.8 * st.mean_score + 0.2 * float(score)
        if timestamp_ms - st.last_emit_ms < self.repeat_ms:
            return []
        if timestamp_ms - self.rule_seen.get(frozenset(pair), -1e18) < self.rule_quiet_ms:
            return []  # the rules already raised this pair
        st.last_emit_ms = timestamp_ms
        st.emitted += 1
        return self._patterns(pair, st, timestamp_ms)

    def _patterns(self, pair: Pair, st: _PairState, timestamp_ms: float) -> List[BehaviorPattern]:
        confidence = float(min(1.0, max(self.threshold, st.mean_score)))
        patterns = []
        for seat, other, direction in ((pair[0], pair[1], "RIGHT"), (pair[1], pair[0], "LEFT")):
            patterns.append(BehaviorPattern(
                pattern_id=str(uuid.uuid4()), seat_id=seat, pattern_type=PatternType.HEADS_TOGETHER.value,
                start_timestamp_ms=st.first_ms, end_timestamp_ms=timestamp_ms, confidence=confidence, quality=0.9,
                primary_direction=direction, target_neighbor_id=other,
                supporting_cues=[f"Pair model: leaning towards the desk-mate (score {st.mean_score:.2f}, "
                                 f"{(timestamp_ms - st.first_ms) / 1000:.1f}s sustained)"],
                metadata={"pair": list(pair), "source": "pair_model", "evidence_segment": st.emitted - 1}))
        return patterns
