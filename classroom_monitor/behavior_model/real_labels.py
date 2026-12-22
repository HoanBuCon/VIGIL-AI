"""Labels of the real demo windows, from the time-anchored ground truth of the three classrooms.

A window is labelled against the episodes of *its own seat*:

* ``SUSPICIOUS`` if at least ``MIN_OVERLAP`` (50%) of its length lies inside SUSPICIOUS episodes;
* ``IGNORE`` if it touches an UNSURE episode, or a SUSPICIOUS one by less than ``MIN_OVERLAP``
  (the boundaries of an episode are only known to about +-2 s, such windows are left out);
* ``NORMAL`` otherwise.

Room 03 is the only room with suspicious episodes: desk-mates leaning over one paper.  The seats
are ``PAIRS`` of desk-mates, the unit by which the cross-validation splits the positives.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

NORMAL, SUSPICIOUS, IGNORE = 0, 1, 2
LABEL_NAMES = ("NORMAL", "SUSPICIOUS", "IGNORE")
MIN_OVERLAP = 0.5
GT_PATH = Path("data/ground_truth/demo_classrooms_gt.json")
# Desk-mates of classroom-03 that have a SUSPICIOUS episode (seats 07/08 only have UNSURE ones)
PAIRS: Tuple[Tuple[int, int], ...] = ((1, 2), (3, 4), (5, 6), (9, 10), (11, 12))


def load_episodes(path: Union[Path, str] = GT_PATH) -> List[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _merge(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out: List[List[float]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _overlap(a0: float, a1: float, intervals: Sequence[Tuple[float, float]]) -> float:
    return sum(max(0.0, min(a1, b) - max(a0, a)) for a, b in intervals)


def label_windows(room: np.ndarray, seat_code: np.ndarray, t_start_ms: np.ndarray, t_end_ms: np.ndarray,
                  episodes: Sequence[dict], min_overlap: float = MIN_OVERLAP) -> np.ndarray:
    """``int8 [N]`` of ``NORMAL`` / ``SUSPICIOUS`` / ``IGNORE`` for windows ``[t_start_ms, t_end_ms]`` of a seat."""
    susp: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    unsure: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}
    for e in episodes:
        target = susp if e["label"] == "SUSPICIOUS" else unsure if e["label"] == "UNSURE" else None
        if target is not None:
            target.setdefault((e["room"], e["seat_code"]), []).append((float(e["start_s"]), float(e["end_s"])))
    susp = {k: _merge(v) for k, v in susp.items()}
    unsure = {k: _merge(v) for k, v in unsure.items()}

    out = np.full(len(room), NORMAL, dtype=np.int8)
    for i in range(len(room)):
        key = (str(room[i]), str(seat_code[i]))
        t0, t1 = float(t_start_ms[i]) / 1000.0, float(t_end_ms[i]) / 1000.0
        length = max(t1 - t0, 1e-6)
        s = _overlap(t0, t1, susp.get(key, ())) / length
        if s >= min_overlap:
            out[i] = SUSPICIOUS
        elif s > 0 or _overlap(t0, t1, unsure.get(key, ())) > 0:
            out[i] = IGNORE
    return out


def seat_number(seat_code: str) -> int:
    """``SEAT-CLASSROOM-03-07`` -> 7."""
    return int(str(seat_code).rsplit("-", 1)[-1])


def pair_index(room: np.ndarray, seat_code: np.ndarray, target_room: str = "classroom-03") -> np.ndarray:
    """Index into ``PAIRS`` of each window's seat (room 03 only), -1 for every other seat."""
    seat_pair = {n: k for k, pair in enumerate(PAIRS) for n in pair}
    return np.array([seat_pair.get(seat_number(c), -1) if r == target_room else -1 for r, c in zip(room, seat_code)], dtype=np.int64)


def count_labels(room: np.ndarray, labels: np.ndarray) -> Dict[str, Dict[str, int]]:
    return {str(r): {n: int(((room == r) & (labels == i)).sum()) for i, n in enumerate(LABEL_NAMES)} for r in np.unique(room)}
