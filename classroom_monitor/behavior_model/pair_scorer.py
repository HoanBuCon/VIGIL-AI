"""Runtime desk-mate scorer: per-seat ring buffers and one batched model call over all occupied pairs.

Not wired into the pipeline.  Mirrors ``scorer.BehaviourScorer``: per processed frame the caller gives
``update`` the COCO-17 keypoints of every occupied seat; every ``stride`` frames the scorer runs the pair
model once over all desk-mate pairs whose two seats were occupied for most of the last ``WINDOW`` frames
and returns ``{(left_seat, right_seat): probability of a lean towards the desk-mate}``.  Pairs come from
``pair.find_pairs`` (seat polygons), left seat first.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from classroom_monitor.gpu_lock import GPU_LOCK

from classroom_monitor.behavior_model.pair import MIN_OCCUPIED, normalise_pair_batch
from classroom_monitor.behavior_model.pair_model import load_pair_model
from classroom_monitor.behavior_model.scorer import _Ring
from classroom_monitor.behavior_model.skeleton import NUM_JOINTS, STRIDE, WINDOW, coco_to_vigil

DEFAULT_CHECKPOINT = Path("data/behavior/checkpoints/pair_demo.pt")
Pair = Tuple[str, str]
Observation = Optional[np.ndarray]  # COCO [17, 3] of the seat, or None when unoccupied


class PairScorer:
    """Lean probability per desk-mate pair from the last 3 s of both people's pose."""

    def __init__(self, pairs: Sequence[Pair], checkpoint: Union[Path, str] = DEFAULT_CHECKPOINT, device: Optional[str] = None,
                 stride: int = STRIDE, min_occupied: float = MIN_OCCUPIED) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        with GPU_LOCK:
            self.model, self.config = load_pair_model(checkpoint, self.device)
        self.threshold = float(self.config.get("threshold", 0.5))
        self.pairs = [tuple(p) for p in pairs]
        self.stride, self.min_occupied = int(stride), float(min_occupied)
        self.rings: Dict[str, _Ring] = {}
        self.frames = 0

    def reset(self, seat: Optional[str] = None) -> None:
        """Forget one seat (its occupant changed) or all of them."""
        if seat is None:
            self.rings.clear()
            self.frames = 0
        else:
            self.rings.pop(seat, None)

    def update(self, frame: Mapping[str, Observation]) -> Optional[Dict[Pair, float]]:
        """Push one frame ``{seat: COCO keypoints or None}``; returns the new scores every ``stride`` frames, else None."""
        seats = [s for s, kp in frame.items() if kp is not None]
        coco = coco_to_vigil(np.stack([np.asarray(frame[s], np.float32) for s in seats])) if seats else np.zeros((0, NUM_JOINTS, 3), np.float32)
        converted = dict(zip(seats, coco))
        for seat in set(frame) | set(self.rings):
            ring = self.rings.get(seat)
            if ring is None:
                if seat not in converted:
                    continue
                ring = self.rings[seat] = _Ring()
            ring.push(converted.get(seat), None)
        for seat in [s for s, r in self.rings.items() if r.n >= WINDOW and not r.occ.any()]:
            del self.rings[seat]
        self.frames += 1
        return self.score() if self.frames % self.stride == 0 else None

    def score(self) -> Dict[Pair, float]:
        """Probabilities of every pair whose two buffers are full and mostly occupied."""
        keys, wins = [], []
        for a, b in self.pairs:
            ra, rb = self.rings.get(a), self.rings.get(b)
            if ra is None or rb is None or ra.n < WINDOW or rb.n < WINDOW:
                continue
            (ka, _, oa), (kb, _, ob) = ra.window(), rb.window()
            if min(oa.mean(), ob.mean()) < self.min_occupied:
                continue
            keys.append((a, b))
            wins.append(np.stack([ka, kb], axis=1))  # [T, 2, 9, 3]
        if not keys:
            return {}
        return dict(zip(keys, self.run_batch(np.stack(wins)).tolist()))

    @torch.no_grad()
    def run_batch(self, windows: np.ndarray) -> np.ndarray:
        """Pixel pair windows ``[B, WINDOW, 2, 9, 3]`` to probabilities ``[B]``."""
        with GPU_LOCK:
            x = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32)).to(self.device)
            return torch.sigmoid(self.model(normalise_pair_batch(x)).float()).cpu().numpy()


def time_scorer(checkpoint: Union[Path, str], pairs: int = 20, repeat: int = 50) -> Dict[str, float]:
    """Milliseconds of one scoring call (``update`` that scores) for ``pairs`` desk-mate pairs, on the GPU if present and on the CPU."""
    rng = np.random.default_rng(0)
    out: Dict[str, float] = {}
    devices = (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]
    for dev in devices:
        names = [(f"L{i}", f"R{i}") for i in range(pairs)]
        sc = PairScorer(names, checkpoint, device=dev, stride=1)
        base = {s: rng.uniform(100, 900, (17, 2)) for p in names for s in p}
        for _ in range(WINDOW):
            sc.update({s: np.concatenate([b + rng.normal(0, 1, (17, 2)), np.full((17, 1), 0.9)], axis=1) for s, b in base.items()})
        for _ in range(5):
            sc.score()
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeat):
            sc.score()
        if dev == "cuda":
            torch.cuda.synchronize()
        out[f"{dev}_ms_score_{pairs}_pairs"] = (time.perf_counter() - t0) / repeat * 1000.0
    return out
