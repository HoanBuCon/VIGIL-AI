"""Training / validation windows: NTU clips re-projected to the views of the real seats.

Pipeline per clip: glitch filter, optional speed and mirror augmentation, projection with a
view drawn near a fitted real seat, detector noise from the measured ``NoiseModel`` and cut
into windows of ``WINDOW`` frames.  Output is in *pixels + confidence*, not normalised: the
model normalises with ``view.normalise`` at load time, exactly as for real windows.

Everything is driven by one ``np.random.Generator``, so a seed gives the same dataset.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from classroom_monitor.behavior_model.ntu_source import NtuCache
from classroom_monitor.behavior_model.skeleton import JOINTS, STRIDE, WINDOW
from classroom_monitor.behavior_model.view import NoiseModel, View, _load_real, project

PathLike = Union[str, Path]
MAX_JOINT_DISTANCE = 1.5  # m from the body origin, beyond it the Kinect tracking glitched
MIN_SHOULDER_WIDTH = 0.15  # m, median over the clip
MIN_FRAMES = 5
MAX_WINDOWS_PER_CLIP = 6
SPEED_RANGE = (0.8, 1.25)
JITTER_FLOOR = 0.02  # shoulder widths per joint; the measured jitter (<0.01) is a lower bound
VIEW_JITTER = (5.0, 10.0, 5.0)  # +- deg on elevation, azimuth, roll
OCCUPIED, MULTIPLE_PERSON = 2, 4  # seat_sequences.STATE_CODES

_LS, _RS = JOINTS.index("l_shoulder"), JOINTS.index("r_shoulder")
# Left <-> right joint permutation for the mirror augmentation
_SWAP = {"l_": "r_", "r_": "l_"}
MIRROR_PERM = np.array([JOINTS.index(_SWAP.get(n[:2], "") + n[2:] if n[:2] in _SWAP else n) for n in JOINTS])


# --------------------------------------------------------------------------- clip cleaning
def clean_sequence(seq: np.ndarray) -> Optional[np.ndarray]:
    """Drop glitched frames of a body-frame ``[T, 9, 3]`` clip; None if the clip is unusable."""
    seq = np.asarray(seq, dtype=np.float32)
    seq = seq[np.linalg.norm(seq, axis=-1).max(axis=1) <= MAX_JOINT_DISTANCE]
    if len(seq) < MIN_FRAMES:
        return None
    if float(np.median(np.linalg.norm(seq[:, _LS] - seq[:, _RS], axis=-1))) < MIN_SHOULDER_WIDTH:
        return None
    return seq


def neutral_frames(cache: NtuCache, a_numbers: Sequence[int] = (11, 12)) -> List[np.ndarray]:
    """Cleaned sequences of the given NTU actions (reading / writing give the neutral pose)."""
    out = []
    for i in np.flatnonzero(np.isin(cache.a_number, list(a_numbers))):
        s = clean_sequence(cache.sequence(int(i)))
        if s is not None:
            out.append(s)
    return out


# --------------------------------------------------------------------------- augmentation
def mirror(seq: np.ndarray) -> np.ndarray:
    """Left-right mirror of a body-frame ``[T, 9, 3]``: negate X and swap the l/r joints."""
    out = np.asarray(seq)[:, MIRROR_PERM].copy()
    out[..., 0] *= -1.0
    return out


def change_speed(seq: np.ndarray, factor: float) -> np.ndarray:
    """Resample at ``factor`` x speed by linear interpolation (factor > 1 gives a shorter clip)."""
    t = len(seq)
    pos = np.arange(0.0, t - 1 + 1e-9, factor)
    if len(pos) < 2:
        return seq
    lo = np.minimum(pos.astype(int), t - 2)
    frac = (pos - lo)[:, None, None].astype(np.float32)
    return (seq[lo] * (1 - frac) + seq[lo + 1] * frac).astype(np.float32)


def make_windows(seq: np.ndarray, rng: np.random.Generator, window: int = WINDOW, stride: int = STRIDE,
                 max_windows: int = MAX_WINDOWS_PER_CLIP) -> np.ndarray:
    """Cut ``[T, ...]`` into ``[W, window, ...]``.

    Clips shorter than a window are placed at a random offset and the first / last pose is held
    to fill it (the person keeps still before and after the action).  Longer clips give a window
    every ``stride`` frames, a random subset of ``max_windows`` if there are more.
    """
    t = len(seq)
    if t < window:
        offset = int(rng.integers(0, window - t + 1))
        idx = np.clip(np.arange(window) - offset, 0, t - 1)
        return seq[idx][None]
    starts = np.arange(0, t - window + 1, stride)
    if len(starts) > max_windows:
        starts = np.sort(rng.choice(starts, size=max_windows, replace=False))
    return np.stack([seq[s:s + window] for s in starts])


# --------------------------------------------------------------------------- views
class ViewSampler:
    """Draws a view near a randomly chosen fitted real seat.

    ``seats`` is a list of ``view_fit.SeatView`` (anything with elevation / azimuth / roll).
    """

    def __init__(self, seats: Sequence[Any], jitter: Tuple[float, float, float] = VIEW_JITTER):
        if not len(seats):
            raise ValueError("no seat views to sample from")
        self.seats = list(seats)
        self.jitter = jitter

    def sample(self, rng: np.random.Generator) -> Tuple[int, View]:
        k = int(rng.integers(len(self.seats)))
        s = self.seats[k]
        je, ja, jr = (rng.uniform(-j, j) for j in self.jitter)
        return k, View(float(np.clip(s.elevation + je, 0.0, 89.0)), float(np.clip(s.azimuth + ja, -90.0, 90.0)),
                       float(s.roll + jr), 1.0)


# --------------------------------------------------------------------------- build
def floored_noise(noise: NoiseModel, floor: float = JITTER_FLOOR) -> NoiseModel:
    return dataclasses.replace(noise, jitter=np.maximum(noise.jitter, floor).astype(np.float32))


@dataclass
class WindowSet:
    X: np.ndarray  # float32 [N, WINDOW, 9, 3] px + conf
    y: np.ndarray  # int64 [N]
    a_number: np.ndarray  # int16 [N]
    subject: np.ndarray  # int16 [N]
    clip: np.ndarray  # int32 [N] index of the clip in the cache
    seat: np.ndarray  # int16 [N] index into the fitted seat views
    view: np.ndarray  # float32 [N, 3] elevation, azimuth, roll
    mirrored: np.ndarray  # bool [N]
    speed: np.ndarray  # float32 [N]

    def save(self, path: PathLike) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **self.__dict__)


def build_split(cache: NtuCache, clips: np.ndarray, sampler: ViewSampler, noise: NoiseModel, views_per_clip: int,
                augment: bool, seed: int, frame_size: Tuple[int, int] = (1920, 1080)) -> WindowSet:
    """All windows of the given clips.  ``augment`` turns on speed and mirror (train only)."""
    rng = np.random.default_rng(seed)
    noise = floored_noise(noise)
    cols: Dict[str, List[Any]] = {k: [] for k in ("X", "y", "a_number", "subject", "clip", "seat", "view", "mirrored", "speed")}
    for i in clips:
        base = clean_sequence(cache.sequence(int(i)))
        if base is None:
            continue
        for _ in range(views_per_clip):
            speed = float(rng.uniform(*SPEED_RANGE)) if augment else 1.0
            flip = bool(augment and rng.random() < 0.5)
            seq = change_speed(base, speed) if augment else base
            if flip:
                seq = mirror(seq)
            seat, view = sampler.sample(rng)
            xy = project(seq, view)
            for w in make_windows(xy, rng):
                cols["X"].append(noise.apply(w, rng, frame_size))
                cols["y"].append(int(cache.group[i]))
                cols["a_number"].append(int(cache.a_number[i]))
                cols["subject"].append(int(cache.subject[i]))
                cols["clip"].append(int(i))
                cols["seat"].append(seat)
                cols["view"].append((view.elevation, view.azimuth, view.roll))
                cols["mirrored"].append(flip)
                cols["speed"].append(speed)
    n = len(cols["y"])
    return WindowSet(
        X=np.stack(cols["X"]).astype(np.float32) if n else np.zeros((0, WINDOW, len(JOINTS), 3), np.float32),
        y=np.asarray(cols["y"], np.int64), a_number=np.asarray(cols["a_number"], np.int16),
        subject=np.asarray(cols["subject"], np.int16), clip=np.asarray(cols["clip"], np.int32),
        seat=np.asarray(cols["seat"], np.int16), view=np.asarray(cols["view"], np.float32).reshape(-1, 3),
        mirrored=np.asarray(cols["mirrored"], bool), speed=np.asarray(cols["speed"], np.float32))


# --------------------------------------------------------------------------- real rooms
def real_windows(real_npz_paths: Sequence[PathLike], min_occupied: float = 0.8, window: int = WINDOW,
                 stride: int = STRIDE) -> Dict[str, np.ndarray]:
    """Every window of every real seat with at least ``min_occupied`` of its frames OCCUPIED / MULTIPLE_PERSON.

    Frames in other states get confidence 0 (what the detector holds there is not the seat's person).
    """
    out: Dict[str, List[Any]] = {k: [] for k in ("X", "room", "seat_code", "t_start_ms", "t_end_ms", "head")}
    for path in real_npz_paths:
        room = _load_real(Path(path))
        with np.load(path, allow_pickle=False) as z:
            head, t_ms = z["head"], z["t_ms"]
        for s, code in enumerate(room["codes"]):
            occ = np.isin(room["state"][s], (OCCUPIED, MULTIPLE_PERSON))
            kp = room["kp"][s].copy()
            kp[~occ] = 0.0
            for a in range(0, len(kp) - window + 1, stride):
                if occ[a:a + window].mean() < min_occupied:
                    continue
                out["X"].append(kp[a:a + window])
                out["room"].append(room["room"])
                out["seat_code"].append(code)
                out["t_start_ms"].append(t_ms[a])
                out["t_end_ms"].append(t_ms[a + window - 1])
                out["head"].append(head[s, a:a + window])
    return {"X": np.stack(out["X"]).astype(np.float32), "room": np.asarray(out["room"]), "seat_code": np.asarray(out["seat_code"]),
            "t_start_ms": np.asarray(out["t_start_ms"], np.float64), "t_end_ms": np.asarray(out["t_end_ms"], np.float64),
            "head": np.stack(out["head"]).astype(np.float32)}
