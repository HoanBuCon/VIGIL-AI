"""Per-seat camera view fitting: which ``View`` makes a neutral NTU pose look like a real seat.

Each real seat has a reference pose (normalised 2D, see ``view.seat_reference_poses``).  A
student sitting at an exam desk is close to the NTU "reading / writing" posture, so projecting
that neutral 3D pose with the right (elevation, azimuth, roll) should land near the real seat
pose.  The fitted views are what the dataset builder samples from, so synthetic windows see the
same perspective distortion as each real seat (near rows look down less than far rows, side
seats see the person at an angle).

Wrists are excluded from the fit: they move, the other joints are the posture.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np

from classroom_monitor.behavior_model.skeleton import JOINTS
from classroom_monitor.behavior_model.view import L_SHO, R_SHO, SeatReference, View

PathLike = Union[str, Path]
DEFAULT_VIEWS_PATH = Path("data/behavior/seat_views.json")
ELEVATION_RANGE = (0.0, 85.0)
AZIMUTH_RANGE = (-90.0, 90.0)
ROLL_RANGE = (-25.0, 25.0)

# Joint weights of the fit: head and shoulders anchor the pose, elbows and hips follow it less closely.
JOINT_WEIGHT = np.array([1.0, 1.0, 1.0, 0.7, 0.7, 0.0, 0.0, 0.5, 0.5])


def neutral_pose(frames_per_sequence: Sequence[np.ndarray]) -> np.ndarray:
    """Median body-frame pose ``[9, 3]`` over all frames of the given (already cleaned) sequences."""
    return np.median(np.concatenate(list(frames_per_sequence), axis=0), axis=0).astype(np.float64)


def project_normalised(pose: np.ndarray, elevation: Any, azimuth: Any, roll: Any) -> np.ndarray:
    """Project one ``[9, 3]`` body pose for ``[N]`` views (degrees), normalised: ``[N, 9, 2]``.

    Same maths as ``view.project`` followed by the shoulder normalisation of ``view.normalise``,
    vectorised over the views.  Views whose shoulders overlap (width under 5 % of the true one)
    return NaN: the normalisation is meaningless there.
    """
    phi, alpha, rho = (np.radians(np.atleast_1d(np.asarray(a, dtype=np.float64))) for a in (elevation, azimuth, roll))
    zero = np.zeros_like(phi)
    right = np.stack([np.cos(alpha), zero, np.sin(alpha)], axis=-1)  # [N, 3]
    up = np.stack([-np.sin(phi) * np.sin(alpha), np.cos(phi), np.sin(phi) * np.cos(alpha)], axis=-1)
    x = pose @ right.T  # [9, N]
    y = -(pose @ up.T)
    cr, sr = np.cos(rho), np.sin(rho)
    xy = np.stack([cr * x - sr * y, sr * x + cr * y], axis=-1).transpose(1, 0, 2)  # [N, 9, 2]
    mid = (xy[:, L_SHO] + xy[:, R_SHO]) / 2.0
    width = np.linalg.norm(xy[:, L_SHO] - xy[:, R_SHO], axis=-1)
    true_width = np.linalg.norm(pose[L_SHO] - pose[R_SHO])
    out = (xy - mid[:, None]) / np.maximum(width, 1e-9)[:, None, None]
    out[width < 0.05 * true_width] = np.nan
    return out


def _cost(pose: np.ndarray, target: np.ndarray, weight: np.ndarray, views: np.ndarray) -> np.ndarray:
    """Weighted RMS distance (shoulder widths) between the projected pose and ``target`` per view ``[N, 3]``."""
    proj = project_normalised(pose, views[:, 0], views[:, 1], views[:, 2])
    sq = ((proj - target[None]) ** 2).sum(axis=-1)  # [N, 9]
    return np.sqrt((sq * weight).sum(axis=1) / weight.sum())


def _grid(centre: Sequence[float], half: float, step: float, ranges: Sequence[Tuple[float, float]]) -> np.ndarray:
    axes = [np.arange(max(lo, c - half), min(hi, c + half) + 1e-9, step) for c, (lo, hi) in zip(centre, ranges)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def fit_seat_view(pose: np.ndarray, target: np.ndarray, joint_rate: np.ndarray, top: int = 5) -> Tuple[View, float]:
    """Best ``View`` (and weighted RMS residual in shoulder widths) of one seat.

    5 degree grid over the whole range, then 1 degree refinement (+-5) around the ``top`` best
    coarse cells (the cost surface has shallow valleys; a single start can pick the wrong one).
    """
    weight = JOINT_WEIGHT * np.asarray(joint_rate, dtype=np.float64)
    ranges = (ELEVATION_RANGE, AZIMUTH_RANGE, ROLL_RANGE)
    coarse = _grid((42.5, 0.0, 0.0), 1e3, 5.0, ranges)
    cost = np.nan_to_num(_cost(pose, target, weight, coarse), nan=np.inf)
    best_v, best_c = coarse[0], np.inf
    for idx in np.argsort(cost)[:top]:
        fine = _grid(coarse[idx], 5.0, 1.0, ranges)
        c = np.nan_to_num(_cost(pose, target, weight, fine), nan=np.inf)
        k = int(np.argmin(c))
        if c[k] < best_c:
            best_v, best_c = fine[k], float(c[k])
    return View(float(best_v[0]), float(best_v[1]), float(best_v[2]), 1.0), best_c


@dataclass
class SeatView:
    """Fitted view of one real seat."""

    room: str
    seat_code: str
    elevation: float
    azimuth: float
    roll: float
    residual: float
    position: Tuple[float, float]  # median mid-shoulder px in the frame
    shoulder_width_px: float


def fit_all(pose: np.ndarray, refs: Sequence[SeatReference]) -> List[SeatView]:
    out: List[SeatView] = []
    for r in refs:
        v, res = fit_seat_view(pose, r.pose.astype(np.float64), r.joint_rate)
        out.append(SeatView(r.room, r.seat_code, v.elevation, v.azimuth, v.roll, res, r.position, r.shoulder_width_px))
    return out


def save_views(views: Sequence[SeatView], pose: np.ndarray, path: PathLike = DEFAULT_VIEWS_PATH) -> None:
    data: Dict[str, Any] = {"joints": list(JOINTS), "neutral_pose": np.asarray(pose).tolist(),
                            "seats": [{**v.__dict__, "position": list(v.position)} for v in views]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


def load_views(path: PathLike = DEFAULT_VIEWS_PATH) -> Tuple[List[SeatView], np.ndarray]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    seats = [SeatView(**{**s, "position": tuple(s["position"])}) for s in data["seats"]]
    return seats, np.asarray(data["neutral_pose"], dtype=np.float64)
