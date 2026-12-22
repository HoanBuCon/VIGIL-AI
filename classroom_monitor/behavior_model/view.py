"""Camera view of the training data: projection, input normalisation and real-footage noise.

NTU skeletons are metric 3D, the model sees pixels from an overhead exam-room camera.  This
module closes the gap in three steps shared by every data source:

* ``project``: body-frame 3D (metres) to image 2D for a camera ``View`` (weak perspective: a
  person is small compared with the distance to the camera, so depth is simply dropped);
* ``normalise``: the model's input scaling (window-level centre and shoulder width), the same
  for real and synthetic windows;
* ``NoiseModel``: jitter, dropouts and confidences *measured* on the real demo rooms, applied
  to projected skeletons so that the synthetic detector noise matches the real one.

Body frame (input of ``project``): metres, origin = mid-shoulder, +Y up, +X = the person's
left, the person faces -Z (a camera in front sits on the -Z side).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np

from classroom_monitor.behavior_model.skeleton import JOINTS, NUM_JOINTS

PathLike = Union[str, Path]
CONF_MIN = 0.3  # below this a joint counts as missing
OCCUPIED = 2  # seat_sequences.STATE_CODES[SeatState.OCCUPIED]
HEAD, L_SHO, R_SHO = 0, 1, 2
DEFAULT_NOISE_PATH = Path("data/behavior/noise_model.json")


# --------------------------------------------------------------------------- projection
@dataclass(frozen=True)
class View:
    """Camera pose around the person plus the image scale."""

    elevation: float = 45.0  # deg, how far the camera looks down (0 eye level, 90 straight above)
    azimuth: float = 0.0  # deg, camera position around the person (0 in front, + towards their left)
    roll: float = 0.0  # deg, small image rotation (positive = clockwise on screen)
    scale: float = 400.0  # px per metre


def project(seq3d: np.ndarray, view: View) -> np.ndarray:
    """Body-frame ``[T, 9, 3]`` metres to image ``[T, 9, 2]`` pixels, centred on the body origin.

    Image convention: x right, y DOWN.  Weak perspective: depth is dropped, not divided by.
    """
    p = np.asarray(seq3d, dtype=np.float64)
    phi, alpha, rho = np.radians([view.elevation, view.azimuth, view.roll])
    # Camera image axes in body coordinates (camera at (sin a cos p, sin p, -cos a cos p)).
    right = np.array([np.cos(alpha), 0.0, np.sin(alpha)])
    up = np.array([-np.sin(phi) * np.sin(alpha), np.cos(phi), np.sin(phi) * np.cos(alpha)])
    x = p @ right
    y = -(p @ up)  # image y grows downwards
    cr, sr = np.cos(rho), np.sin(rho)
    xr, yr = cr * x - sr * y, sr * x + cr * y  # clockwise on screen because y points down
    return (np.stack([xr, yr], axis=-1) * view.scale).astype(np.float32)


# --------------------------------------------------------------------------- normalisation
def _split(seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    seq = np.asarray(seq, dtype=np.float32)
    conf = seq[..., 2] if seq.shape[-1] > 2 else np.ones(seq.shape[:-1], dtype=np.float32)
    return seq[..., :2], conf


def _shoulders(xy: np.ndarray, conf: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mid-shoulder ``[T,2]``, width ``[T]`` and the frames where both shoulders are present."""
    ok = (conf[:, L_SHO] >= CONF_MIN) & (conf[:, R_SHO] >= CONF_MIN)
    mid = (xy[:, L_SHO] + xy[:, R_SHO]) / 2.0
    width = np.linalg.norm(xy[:, L_SHO] - xy[:, R_SHO], axis=-1)
    return mid, width, ok


def normalise_params(seq2d: np.ndarray) -> Tuple[np.ndarray, float]:
    """Window centre ``[2]`` and scale (shoulder width) used by ``normalise``.

    Medians over the frames with both shoulders, so one bad frame does not move the window and
    motion inside the window is kept.  Fallbacks when the shoulders never appear: centre of the
    present joints, scale from their extent (and 1 if nothing is present).
    """
    xy, conf = _split(seq2d)
    mid, width, ok = _shoulders(xy, conf)
    present = conf >= CONF_MIN
    if ok.any():
        centre, scale = np.median(mid[ok], axis=0), float(np.median(width[ok]))
    elif present.any():
        pts = xy[present]
        centre, scale = np.median(pts, axis=0), float(np.ptp(pts, axis=0).max()) * 0.5
    else:
        centre, scale = np.zeros(2, dtype=np.float32), 1.0
    return centre.astype(np.float32), max(scale, 1e-3)


def normalise(seq2d: np.ndarray) -> np.ndarray:
    """``[T, 9, 2|3]`` to the model input, same shape: ``(xy - centre) / shoulder_width``.

    Missing joints (conf < 0.3) are set to (0, 0) with their confidence kept, so the model
    cannot read a stale position from them.
    """
    seq = np.asarray(seq2d, dtype=np.float32)
    xy, conf = _split(seq)
    centre, scale = normalise_params(seq)
    out = np.where((conf >= CONF_MIN)[..., None], (xy - centre) / scale, 0.0)
    if seq.shape[-1] > 2:
        out = np.concatenate([out, seq[..., 2:3]], axis=-1)
    return out.astype(np.float32)


# --------------------------------------------------------------------------- real seats
@dataclass
class SeatReference:
    """Median normalised pose of one real occupant (what NTU views are matched against)."""

    room: str
    seat_code: str
    pose: np.ndarray  # [9, 2] normalised by each frame's own mid-shoulder and shoulder width
    joint_rate: np.ndarray  # [9] share of used frames where the joint is present
    shoulder_width_px: float
    num_frames: int
    position: Tuple[float, float]  # median mid-shoulder (x, y) px


def _load_real(path: Path) -> Dict[str, Any]:
    d = np.load(path, allow_pickle=False)
    frame = (1920, 1080)
    meta = path.with_name(path.stem + "_meta.json")
    if meta.exists():
        frame = tuple(json.loads(meta.read_text(encoding="utf-8")).get("frame_size", frame))
    return {"codes": [str(c) for c in d["seat_codes"]], "kp": d["keypoints"], "state": d["state"],
            "frame": (int(frame[0]), int(frame[1])), "room": path.stem}


def seat_reference_poses(real_npz_paths: Sequence[PathLike], min_frames: int = 15) -> List[SeatReference]:
    """One record per real seat with at least ``min_frames`` OCCUPIED frames with head and both shoulders."""
    refs: List[SeatReference] = []
    for path in real_npz_paths:
        room = _load_real(Path(path))
        for s, code in enumerate(room["codes"]):
            kp = room["kp"][s]
            conf = kp[..., 2]
            use = (room["state"][s] == OCCUPIED) & (conf[:, HEAD] >= CONF_MIN) & (conf[:, L_SHO] >= CONF_MIN) & (conf[:, R_SHO] >= CONF_MIN)
            if use.sum() < min_frames:
                continue
            kp = kp[use]
            mid, width, _ = _shoulders(kp[..., :2], kp[..., 2])
            width = np.maximum(width, 1e-3)
            norm = (kp[..., :2] - mid[:, None]) / width[:, None, None]
            present = kp[..., 2] >= CONF_MIN
            pose = np.nanmedian(np.where(present[..., None], norm, np.nan), axis=0)
            refs.append(SeatReference(room["room"], code, np.nan_to_num(pose).astype(np.float32),
                                      present.mean(axis=0).astype(np.float32), float(np.median(width)), int(use.sum()),
                                      (float(np.median(mid[:, 0])), float(np.median(mid[:, 1])))))
    return refs


# --------------------------------------------------------------------------- noise model
def _mad_sigma(x: np.ndarray) -> float:
    """Gaussian-equivalent sigma from the median absolute deviation (robust to real motion)."""
    if x.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _runs(flag: np.ndarray) -> List[int]:
    """Lengths of the True runs of a 1D bool array."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flag.astype(np.int8), [0]])))
    return (edges[1::2] - edges[0::2]).tolist()


@dataclass
class NoiseModel:
    """Detector noise measured on the real rooms, in shoulder-width units where it scales."""

    jitter: np.ndarray  # [9] sigma per axis of the frame-to-frame noise, shoulder widths
    bin_edges: np.ndarray  # [B-1] shoulder width px separating the size bins
    missing_rate: np.ndarray  # [B, 9] share of OCCUPIED frames with conf < CONF_MIN, per size bin
    run_length: np.ndarray  # [9] mean length (frames) of a missing run
    conf_quantiles: np.ndarray  # [9, Q] quantiles of the confidence of present joints
    width_quantiles: np.ndarray  # [101] percentiles of the per-seat median shoulder width px
    seats: np.ndarray  # [N, 3] per real seat: width px, x / frame width, y / frame height

    @classmethod
    def fit(cls, real_npz_paths: Sequence[PathLike], still_thr: float = 0.08, num_bins: int = 3,
            num_quantiles: int = 101) -> "NoiseModel":
        """Measure on OCCUPIED frames.  Still = the mid-shoulder moves < ``still_thr`` widths per frame
        over a +-2 frame neighbourhood (a window, not the pair itself, to not truncate the jitter)."""
        seats: List[Tuple[float, float, float]] = []
        missing_by_seat: List[np.ndarray] = []
        diffs: List[List[np.ndarray]] = [[] for _ in range(NUM_JOINTS)]
        runs: List[List[int]] = [[] for _ in range(NUM_JOINTS)]
        confs: List[List[np.ndarray]] = [[] for _ in range(NUM_JOINTS)]
        for path in real_npz_paths:
            room = _load_real(Path(path))
            fw, fh = room["frame"]
            for s in range(len(room["codes"])):
                kp, occ = room["kp"][s], room["state"][s] == OCCUPIED
                mid, width, both = _shoulders(kp[..., :2], kp[..., 2])
                if (occ & both).sum() < 10:
                    continue
                w = float(np.median(width[occ & both]))
                seats.append((w, float(np.median(mid[occ & both, 0])) / fw, float(np.median(mid[occ & both, 1])) / fh))
                present = kp[..., 2] >= CONF_MIN
                missing_by_seat.append(~present[occ])
                for j in range(NUM_JOINTS):
                    confs[j].append(kp[occ & present[:, j], j, 2])
                pad = np.concatenate([[0], occ.astype(np.int8), [0]])
                edges = np.flatnonzero(np.diff(pad))
                for a, b in zip(edges[0::2], edges[1::2]):
                    for j in range(NUM_JOINTS):
                        runs[j] += _runs(~present[a:b, j])
                    if b - a < 3:
                        continue
                    ok = both[a:b - 1] & both[a + 1:b]
                    move = np.where(ok, np.linalg.norm(mid[a + 1:b] - mid[a:b - 1], axis=-1) / w, np.inf)
                    padded = np.pad(move, 2, constant_values=np.inf)
                    still = np.max([padded[k:k + move.size] for k in range(5)], axis=0) < still_thr
                    pair = present[a:b - 1] & present[a + 1:b] & still[:, None]
                    d = (kp[a + 1:b, :, :2] - kp[a:b - 1, :, :2]) / w
                    for j in range(NUM_JOINTS):
                        diffs[j].append(d[pair[:, j], j].ravel())
        if not seats:
            raise ValueError("no OCCUPIED seat with both shoulders in the given files")
        seats_a = np.asarray(seats, dtype=np.float32)
        edges = np.quantile(seats_a[:, 0], np.linspace(0, 1, num_bins + 1)[1:-1])
        bins = np.digitize(seats_a[:, 0], edges)
        overall = np.concatenate(missing_by_seat).mean(axis=0)
        rate = np.stack([np.concatenate([m for m, k in zip(missing_by_seat, bins) if k == b]).mean(axis=0)
                         if (bins == b).any() else overall for b in range(num_bins)]).astype(np.float32)
        jitter = np.array([_mad_sigma(np.concatenate(d)) / np.sqrt(2) if d else np.nan for d in diffs], dtype=np.float32)
        jitter = np.where(np.isfinite(jitter), jitter, np.nanmedian(jitter))  # diff of two samples has sqrt(2) sigma
        run = np.array([np.mean(r) if r else 1.0 for r in runs], dtype=np.float32)
        qs = np.linspace(0, 1, num_quantiles)
        cq = np.stack([np.quantile(np.concatenate(c), qs) if sum(len(x) for x in c) else np.full(num_quantiles, 0.5)
                       for c in confs]).astype(np.float32)
        return cls(jitter, edges.astype(np.float32), rate, np.maximum(run, 1.0), cq,
                   np.percentile(seats_a[:, 0], np.arange(101)).astype(np.float32), seats_a)

    def save(self, path: PathLike = DEFAULT_NOISE_PATH) -> None:
        data: Dict[str, Any] = {k: np.asarray(v).tolist() for k, v in self.__dict__.items()}
        data["joints"] = list(JOINTS)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: PathLike = DEFAULT_NOISE_PATH) -> "NoiseModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{k: np.asarray(data[k], dtype=np.float32) for k in cls.__dataclass_fields__})

    def dropout_chain(self, rate: np.ndarray, num_frames: int, rng: np.random.Generator) -> np.ndarray:
        """Missing mask ``[T, 9]``: a two-state Markov chain per joint.

        Mean missing run = ``run_length`` and stationary missing share = ``rate``: dropouts come
        in runs of several frames, as real wrists do, instead of independent flicker.
        """
        rate = np.clip(np.asarray(rate, dtype=np.float64), 0.0, 0.999)
        leave = np.minimum(1.0 / self.run_length, 1.0)  # missing -> present
        enter = np.minimum(rate / (1.0 - rate) * leave, 1.0)  # present -> missing
        missing = np.zeros((num_frames, NUM_JOINTS), dtype=bool)
        state = rng.random(NUM_JOINTS) < rate
        for t in range(num_frames):
            missing[t] = state
            u = rng.random(NUM_JOINTS)
            state = np.where(state, u >= leave, u < enter)
        return missing

    def sample_confidence(self, num_frames: int, rng: np.random.Generator) -> np.ndarray:
        """Confidences ``[T, 9]`` drawn from each joint's empirical quantile curve (inverse CDF)."""
        u = rng.random((num_frames, NUM_JOINTS))
        grid = np.linspace(0, 1, self.conf_quantiles.shape[1])
        return np.stack([np.interp(u[:, j], grid, self.conf_quantiles[j]) for j in range(NUM_JOINTS)], axis=1)

    def apply(self, seq2d: np.ndarray, rng: np.random.Generator, frame_size: Tuple[int, int] = (1920, 1080)) -> np.ndarray:
        """Projected skeleton ``[T, 9, 2]`` (any unit) to a detector-like ``[T, 9, 3]`` (px, conf).

        The skeleton is rescaled so its median shoulder width equals that of a real seat drawn
        from the fitted ones and placed at that seat's (slightly shifted) position, so size and
        image position keep their real relation (near rows are bigger).
        """
        xy = np.asarray(seq2d, dtype=np.float64)[..., :2]
        t = xy.shape[0]
        in_scale = max(float(np.median(np.linalg.norm(xy[:, L_SHO] - xy[:, R_SHO], axis=-1))), 1e-6)
        mid = np.median((xy[:, L_SHO] + xy[:, R_SHO]) / 2.0, axis=0)

        w_px, fx, fy = (float(v) for v in self.seats[rng.integers(len(self.seats))])
        w_px *= float(np.exp(rng.normal(0.0, 0.08)))
        b = min(int(np.digitize(w_px, self.bin_edges)), len(self.missing_rate) - 1)
        centre = np.array([fx * frame_size[0] + rng.normal(0, 0.01 * frame_size[0]),
                           fy * frame_size[1] + rng.normal(0, 0.01 * frame_size[1])])
        centre = np.clip(centre, 0, [frame_size[0] - 1, frame_size[1] - 1])

        out_xy = (xy - mid) / in_scale * w_px + centre
        out_xy = out_xy + rng.normal(size=out_xy.shape) * self.jitter[None, :, None] * w_px
        conf = np.clip(self.sample_confidence(t, rng), CONF_MIN, 1.0)  # present joints are >= CONF_MIN
        out = np.concatenate([out_xy, conf[..., None]], axis=-1)
        out[self.dropout_chain(self.missing_rate[b], t, rng)] = 0.0
        return out.astype(np.float32)
