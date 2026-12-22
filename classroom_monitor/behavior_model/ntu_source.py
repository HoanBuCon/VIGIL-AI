"""NTU RGB+D 120 skeletons turned into canonical 3D upper-body sequences of the VIGIL contract.

The behaviour model is trained on what NTU people do, seen from the real classroom camera.
Every sequence is therefore stored in a *body frame*, independent of where the Kinect was,
so that a later step only has to choose a camera view and project:

* units: metres, 10 fps (every 3rd frame of the 30 fps source), all-zero frames dropped;
* origin: mid-shoulder of the sequence's median pose.  Frames are only translated by that
  one origin, never centred one by one, because body sway is part of the behaviour;
* +Y is up (mid-hip to mid-shoulder, median over the sequence);
* the person faces -Z, i.e. a camera in front of the person sits at -Z and looks along +Z;
* +X is the person's *left* (so the left shoulder has x > 0).

Handedness: the source (Kinect camera space) is right-handed, so physically
``left x up = forward``.  Axes (x, y, z) = (left, up, back) are therefore a *left-handed*
frame (the usual picture of a camera looking at the person: image-right = person's left,
up, depth growing away from the camera).  The rotation matrix has determinant -1 on
purpose; no point is mirrored.  Verified on real NTU data: hands writing or eating land at
z < 0, in front of the chest.  For pairs the first person's frame is used for both so their
relative position survives.
"""

from __future__ import annotations

import argparse
import pickle
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .skeleton import GROUPS, JOINTS, NTU_GROUP, NTU_PAIR, kinect_to_vigil

SOURCE_FPS = 30
STEP = 3  # 30 fps -> 10 fps
MIN_FRAMES = 5  # shorter sequences carry no behaviour

NTU_PKL = Path("data/external/ntu/ntu120_3d.pkl")
CACHE_SINGLE = Path("data/behavior/ntu_vigil9.npz")
CACHE_PAIRS = Path("data/behavior/ntu_pairs_vigil9.npz")

_NAME = re.compile(r"S(\d+)C(\d+)P(\d+)R(\d+)A(\d+)")
_HEAD, _LS, _RS, _LH, _RH = (JOINTS.index(n) for n in ("head", "l_shoulder", "r_shoulder", "l_hip", "r_hip"))


def parse_name(frame_dir: str) -> Tuple[int, int]:
    """(subject, A-number) of a frame_dir like ``S001C001P001R001A001``."""
    m = _NAME.search(frame_dir)
    if m is None:
        raise ValueError(f"unexpected NTU sample name: {frame_dir!r}")
    return int(m.group(3)), int(m.group(5))


def _nonzero_frames(kp: np.ndarray) -> np.ndarray:
    """``[T]`` mask of frames with any non-zero coordinate; ``kp`` is ``[T, ...]``."""
    return np.abs(kp.reshape(kp.shape[0], -1)).sum(axis=1) > 0


def canonical_axes(seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Origin ``[3]`` and axes ``[3, 3]`` (columns = left, up, back; det -1, see module doc) of a ``[T, 9, 3]`` sequence."""
    seq = np.asarray(seq, dtype=np.float64)
    mid_sh = seq[:, (_LS, _RS)].mean(axis=1)
    mid_hip = seq[:, (_LH, _RH)].mean(axis=1)
    origin = np.median(mid_sh, axis=0)
    up = origin - np.median(mid_hip, axis=0)
    left0 = np.median(seq[:, _LS] - seq[:, _RS], axis=0)
    up /= np.linalg.norm(up) + 1e-9
    forward = np.cross(left0, up)  # right-handed source: left x up = forward (back to chest)
    forward /= np.linalg.norm(forward) + 1e-9
    # Re-orthogonalise: the shoulder line is only roughly perpendicular to the spine
    left = np.cross(up, forward)
    back = -forward
    return origin.astype(np.float32), np.stack([left, up, back], axis=1).astype(np.float32)


def to_body_frame(seq: np.ndarray, origin: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """Express ``[..., 9, 3]`` points in the body frame (translate by ``origin``, then rotate)."""
    return ((np.asarray(seq, dtype=np.float32) - origin) @ rot).astype(np.float32)


def _person_score(kp: np.ndarray) -> Tuple[int, float]:
    """(valid frames, motion) of one ``[T, 25, 3]`` person, to pick the real body among M."""
    valid = _nonzero_frames(kp)
    moving = float(np.abs(np.diff(kp[valid], axis=0)).sum()) if valid.sum() > 1 else 0.0
    return int(valid.sum()), moving


def _to_10fps(kp: np.ndarray) -> np.ndarray:
    """``[T, 25, 3]`` Kinect at 30 fps to 10 fps ``[T', 9, 3]``, all-zero frames dropped."""
    sub = np.asarray(kp[::STEP], dtype=np.float32)
    return kinect_to_vigil(sub[_nonzero_frames(sub)])


def single_sequence(keypoint: np.ndarray) -> Optional[np.ndarray]:
    """Canonical ``[T, 9, 3]`` of the main body of a ``[M, T, 25, 3]`` sample (None if too short)."""
    kp = np.asarray(keypoint)
    main = max(range(kp.shape[0]), key=lambda m: _person_score(kp[m]))
    seq = _to_10fps(kp[main])
    if len(seq) < MIN_FRAMES:
        return None
    origin, rot = canonical_axes(seq)
    return to_body_frame(seq, origin, rot)


def pair_sequence(keypoint: np.ndarray) -> Optional[np.ndarray]:
    """Canonical ``[T, 2, 9, 3]`` of two people in the first person's frame (None if unusable)."""
    kp = np.asarray(keypoint)
    if kp.shape[0] < 2:
        return None
    sub = np.asarray(kp[:2, ::STEP], dtype=np.float32)
    both = _nonzero_frames(sub[0]) & _nonzero_frames(sub[1])
    if both.sum() < MIN_FRAMES:
        return None
    pair = kinect_to_vigil(sub[:, both]).transpose(1, 0, 2, 3)  # [T, 2, 9, 3]
    origin, rot = canonical_axes(pair[:, 0])
    return to_body_frame(pair, origin, rot)


@dataclass
class NtuCache:
    """Variable-length sequences stored back to back: ``frames[offsets[i]:offsets[i + 1]]``."""

    frames: np.ndarray  # [F, 9, 3] (singles) or [F, 2, 9, 3] (pairs), metres, body frame
    offsets: np.ndarray  # [N + 1] int64
    a_number: np.ndarray  # [N] NTU action number (1-based)
    group: np.ndarray  # [N] index into GROUPS, -1 for pairs
    subject: np.ndarray  # [N] subject id of the (first) person
    is_train: np.ndarray  # [N] bool, official cross-subject training split

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def sequence(self, i: int) -> np.ndarray:
        return self.frames[self.offsets[i] : self.offsets[i + 1]]

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)


def _pack(seqs: List[np.ndarray], a: List[int], group: List[int], subject: List[int], train: List[bool], tail: Tuple[int, ...]) -> NtuCache:
    lengths = np.array([len(s) for s in seqs], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    frames = np.concatenate(seqs, axis=0).astype(np.float32) if seqs else np.zeros((0,) + tail, dtype=np.float32)
    return NtuCache(
        frames=frames,
        offsets=offsets,
        a_number=np.asarray(a, dtype=np.int16),
        group=np.asarray(group, dtype=np.int8),
        subject=np.asarray(subject, dtype=np.int16),
        is_train=np.asarray(train, dtype=bool),
    )


def build_from_ntu(data: Dict[str, Any]) -> Tuple[NtuCache, NtuCache]:
    """Singles and pairs caches from the unpickled NTU dict (``split`` + ``annotations``)."""
    train = set(data["split"]["xsub_train"])
    one: Tuple[List, List, List, List, List] = ([], [], [], [], [])
    two: Tuple[List, List, List, List, List] = ([], [], [], [], [])
    for ann in data["annotations"]:
        name = ann["frame_dir"]
        subject, a = parse_name(name)
        if a in NTU_GROUP:
            seq, out, g = single_sequence(ann["keypoint"]), one, GROUPS.index(NTU_GROUP[a])
        elif a in NTU_PAIR:
            seq, out, g = pair_sequence(ann["keypoint"]), two, -1
        else:
            continue
        if seq is None:
            continue
        for lst, v in zip(out, (seq, a, g, subject, name in train)):
            lst.append(v)
    return _pack(*one, tail=(9, 3)), _pack(*two, tail=(2, 9, 3))


def save_cache(cache: NtuCache, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frames=cache.frames,
        offsets=cache.offsets,
        a_number=cache.a_number,
        group=cache.group,
        subject=cache.subject,
        is_train=cache.is_train,
    )


def load_ntu_cache(path: Path = CACHE_SINGLE) -> NtuCache:
    with np.load(Path(path)) as z:
        return NtuCache(**{k: z[k] for k in ("frames", "offsets", "a_number", "group", "subject", "is_train")})


def build(pkl: Path = NTU_PKL, single_out: Path = CACHE_SINGLE, pairs_out: Path = CACHE_PAIRS) -> Tuple[NtuCache, NtuCache]:
    with open(pkl, "rb") as f:
        data = pickle.load(f)
    singles, pairs = build_from_ntu(data)
    del data
    save_cache(singles, single_out)
    save_cache(pairs, pairs_out)
    return singles, pairs


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Build the canonical NTU RGB+D 120 upper-body caches.")
    ap.add_argument("--build", action="store_true", help="read the NTU pickle and write the two .npz caches")
    ap.add_argument("--pkl", type=Path, default=NTU_PKL)
    args = ap.parse_args(argv)
    if not args.build:
        ap.error("nothing to do; pass --build")
    t0 = time.time()
    singles, pairs = build(args.pkl)
    print(f"singles: {len(singles)} sequences, {len(singles.frames)} frames; pairs: {len(pairs)} sequences, {len(pairs.frames)} frames ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
