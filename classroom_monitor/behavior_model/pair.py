"""Desk-mate pairs: which seats form a pair, pair windows, their joint normalisation and their labels.

One person's skeleton cannot show "leaning towards the desk-mate"; the pair model reads both
people of a desk in one frame of reference:

* ``find_pairs``: left / right desk-mates from the seat polygons (same row, side by side);
* ``pair_windows``: ``WINDOW`` frames of both seats, both occupied at least 80%, ``[N, T, 2, 9, 3]``
  in pixels, person 0 = the seat on the left of the image;
* ``normalise_pair``: centre = midpoint of the two mid-shoulders, scale = mean of the two shoulder
  widths (medians over the window, as ``view.normalise``), persons ordered left to right;
* ``label_pair_windows``: POSITIVE if a SUSPICIOUS episode of either seat covers at least half of
  the window, IGNORE if either seat touches an UNSURE episode or a SUSPICIOUS one by less than half,
  else NEGATIVE (the per-seat rule of ``real_labels``, combined over the two seats).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from classroom_monitor.behavior_model.real_labels import IGNORE, NORMAL, SUSPICIOUS, label_windows
from classroom_monitor.behavior_model.scorer import _masked_median
from classroom_monitor.behavior_model.skeleton import NUM_JOINTS, STRIDE, WINDOW
from classroom_monitor.behavior_model.view import CONF_MIN, HEAD, L_SHO, R_SHO

OCCUPIED, MULTIPLE_PERSON = 2, 4  # seat_sequences.STATE_CODES
MIN_OCCUPIED = 0.8
NEGATIVE, POSITIVE = NORMAL, SUSPICIOUS  # window labels of a pair (IGNORE as in ``real_labels``)
# Desk-mate geometry (polygon centroids, bounding boxes): see ``find_pairs``
GAP_MIN, GAP_MAX = 0.35, 1.25  # horizontal centroid distance / mean polygon width
ROW_TOL = 0.30  # vertical centroid distance / mean polygon height
MAX_X_OVERLAP = 0.7  # horizontal overlap of the bounding boxes / the narrower one
# Joint order swap of a mirrored person (l <-> r)
MIRROR_JOINT = (0, 2, 1, 4, 3, 6, 5, 8, 7)


# --------------------------------------------------------------------------- pairs
def find_pairs(polygons: Mapping[str, Sequence[Sequence[float]]]) -> List[Tuple[str, str]]:
    """Desk-mates ``(left_seat, right_seat)`` from ``{seat_code: polygon [[x, y], ...]}`` (image pixels).

    A candidate is a seat to the right of another in the same row: the vertical distance of the
    centroids is at most ``ROW_TOL`` of the polygons' mean height, the horizontal one between
    ``GAP_MIN`` and ``GAP_MAX`` of their mean width (the desks of a row are not slanted by more
    than that, the rows of a perspective view are) and the boxes do not overlap by more than
    ``MAX_X_OVERLAP`` (that would be a seat in front or behind).  Candidates are taken
    greedily, the tightest first (horizontal gap plus twice the vertical offset), each seat
    in at most one pair.  Pairs are sorted by the left seat's position (row by row, left to right).
    """
    codes = list(polygons)
    pts = [np.asarray(polygons[c], dtype=np.float64) for c in codes]
    cen = np.array([p.mean(0) for p in pts])
    lo, hi = np.array([p.min(0) for p in pts]), np.array([p.max(0) for p in pts])
    size = hi - lo
    cand = []
    for i in range(len(codes)):
        for j in range(len(codes)):
            dx, dy = cen[j] - cen[i]
            if i == j or dx <= 0:
                continue
            mw, mh = (size[i, 0] + size[j, 0]) / 2.0, (size[i, 1] + size[j, 1]) / 2.0
            a, b = dx / mw, abs(dy) / mh
            overlap = max(0.0, min(hi[i, 0], hi[j, 0]) - max(lo[i, 0], lo[j, 0])) / max(min(size[i, 0], size[j, 0]), 1e-6)
            if GAP_MIN <= a <= GAP_MAX and b <= ROW_TOL and overlap <= MAX_X_OVERLAP:
                cand.append((a + 2.0 * b, i, j))
    used: set = set()
    pairs: List[Tuple[int, int]] = []
    for _, i, j in sorted(cand):
        if i not in used and j not in used:
            used |= {i, j}
            pairs.append((i, j))
    pairs.sort(key=lambda p: (round(cen[p[0], 1] / 60.0), cen[p[0], 0]))
    return [(codes[i], codes[j]) for i, j in pairs]


# --------------------------------------------------------------------------- normalisation
def normalise_pair_batch(x: torch.Tensor, order: bool = True) -> torch.Tensor:
    """Pixel pair windows ``[B, T, 2, 9, 3]`` (x, y, conf) to the model input, same shape.

    ``(xy - centre) / scale`` with the centre the midpoint of the two mid-shoulders and the scale
    the mean shoulder width, both medians over the frames where both people's shoulders are seen
    (one person's, then the present joints, as fallbacks, like ``view.normalise_params``).  Missing
    joints (conf < 0.3) are set to (0, 0), their confidence kept.  With ``order`` the people are
    swapped where person 0's median mid-shoulder lies to the right of person 1's.
    """
    b, t = x.shape[:2]
    present = x[..., 2] >= CONF_MIN  # [B, T, 2, 9]

    def sho(xx: torch.Tensor, pr: torch.Tensor):
        ok = pr[..., L_SHO] & pr[..., R_SHO]  # [B, T, 2]
        mid = (xx[..., L_SHO, :2] + xx[..., R_SHO, :2]) / 2.0  # [B, T, 2, 2]
        width = (xx[..., L_SHO, :2] - xx[..., R_SHO, :2]).norm(dim=-1)  # [B, T, 2]
        return ok, mid, width

    ok, mid, width = sho(x, present)
    if order:
        med_x = torch.stack([_masked_median(mid[:, :, p, 0], ok[:, :, p]) for p in (0, 1)], dim=1)  # [B, 2]
        swap = (med_x[:, 0] > med_x[:, 1]) & ok[:, :, 0].any(1) & ok[:, :, 1].any(1)
        x = torch.where(swap[:, None, None, None, None], x.flip(2), x)
        present = x[..., 2] >= CONF_MIN
        ok, mid, width = sho(x, present)
    xy, conf = x[..., :2], x[..., 2]

    both = ok[:, :, 0] & ok[:, :, 1]  # [B, T]
    c_both = (mid[:, :, 0] + mid[:, :, 1]) / 2.0
    s_both = (width[:, :, 0] + width[:, :, 1]) / 2.0
    any_ok = ok.any(2)
    n_ok = ok.sum(2).clamp(min=1).to(x.dtype)
    c_any = (mid * ok[..., None]).sum(2) / n_ok[..., None]
    s_any = (width * ok).sum(2) / n_ok

    def med(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return _masked_median(values, valid)

    cx = lambda c, v: torch.stack([med(c[..., 0], v), med(c[..., 1], v)], dim=-1)  # noqa: E731
    flat = present.reshape(b, -1)
    pts = xy.reshape(b, -1, 2)
    c_pts = torch.stack([med(pts[..., 0], flat), med(pts[..., 1], flat)], dim=-1)
    big = torch.finfo(x.dtype).max
    lo = torch.where(flat[..., None], pts, torch.full_like(pts, big)).amin(1)
    hi = torch.where(flat[..., None], pts, torch.full_like(pts, -big)).amax(1)
    s_pts = torch.where(flat.any(1), (hi - lo).amax(-1) * 0.5, torch.ones(b, device=x.device, dtype=x.dtype))

    has_both, has_any = both.any(1), any_ok.any(1)
    centre = torch.where(has_both[:, None], cx(c_both, both), torch.where(has_any[:, None], cx(c_any, any_ok), c_pts))
    scale = torch.where(has_both, med(s_both, both), torch.where(has_any, med(s_any, any_ok), s_pts)).clamp(min=1e-3)
    out = torch.where(present[..., None], (xy - centre[:, None, None, None]) / scale[:, None, None, None, None], torch.zeros_like(xy))
    return torch.cat([out, conf[..., None]], dim=-1)


def normalise_pair(window: np.ndarray, order: bool = True) -> np.ndarray:
    """``normalise_pair_batch`` of one window ``[T, 2, 9, 3]`` (numpy)."""
    w = torch.from_numpy(np.ascontiguousarray(window, dtype=np.float32))[None]
    return normalise_pair_batch(w, order).numpy()[0]


def normalise_pairs(windows: np.ndarray, order: bool = True, batch: int = 2048) -> np.ndarray:
    """``normalise_pair_batch`` of many windows ``[N, T, 2, 9, 3]`` (numpy)."""
    arr = np.asarray(windows, dtype=np.float32)
    if not len(arr):
        return arr.copy()
    return np.concatenate([normalise_pair_batch(torch.from_numpy(arr[i:i + batch]), order).numpy() for i in range(0, len(arr), batch)])


def mirror_pairs(x: torch.Tensor) -> torch.Tensor:
    """Mirror normalised pairs ``[B, T, 2, 9, 3]`` left-right: x -> -x, people and left / right joints swapped."""
    flipped = x.flip(2)[:, :, :, list(MIRROR_JOINT)]
    return torch.cat([-flipped[..., :1], flipped[..., 1:]], dim=-1)


# --------------------------------------------------------------------------- windows
def load_room(path: Union[Path, str]) -> Dict[str, Any]:
    """``classroom-0x.npz`` and its ``_meta.json``: seat codes, pixel keypoints, head pose, states, times, polygons."""
    path = Path(path)
    meta = json.loads(path.with_name(path.stem + "_meta.json").read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as z:
        return {"room": path.stem, "codes": [str(c) for c in z["seat_codes"]], "kp": z["keypoints"], "head": z["head"], "state": z["state"],
                "t_ms": z["t_ms"], "polygons": meta["polygons"]}


def pair_windows(room: Mapping[str, Any], pairs: Optional[Sequence[Tuple[str, str]]] = None, window: int = WINDOW, stride: int = STRIDE,
                 min_occupied: float = MIN_OCCUPIED) -> Dict[str, np.ndarray]:
    """Every window of every desk-mate pair with both seats at least ``min_occupied`` occupied.

    Frames of a seat that is not OCCUPIED / MULTIPLE_PERSON get confidence 0 (what the detector holds
    there is not the seat's person).  ``X`` is ``[N, window, 2, 9, 3]`` in pixels, person 0 = left seat.
    """
    codes = list(room["codes"])
    index = {c: i for i, c in enumerate(codes)}
    pairs = list(find_pairs(room["polygons"]) if pairs is None else pairs)
    occ = np.isin(room["state"], (OCCUPIED, MULTIPLE_PERSON))  # [S, T]
    kp = np.where(occ[..., None, None], room["kp"], 0.0).astype(np.float32)
    t_ms = np.asarray(room["t_ms"], dtype=np.float64)
    out: Dict[str, List[Any]] = {k: [] for k in ("X", "pair", "t_start_ms", "t_end_ms")}
    for k, (a, b) in enumerate(pairs):
        ia, ib = index[a], index[b]
        for s in range(0, kp.shape[1] - window + 1, stride):
            if min(occ[ia, s:s + window].mean(), occ[ib, s:s + window].mean()) < min_occupied:
                continue
            out["X"].append(np.stack([kp[ia, s:s + window], kp[ib, s:s + window]], axis=1))
            out["pair"].append(k)
            out["t_start_ms"].append(t_ms[s])
            out["t_end_ms"].append(t_ms[s + window - 1])
    n = len(out["X"])
    return {"X": np.stack(out["X"]).astype(np.float32) if n else np.zeros((0, window, 2, NUM_JOINTS, 3), np.float32),
            "pair": np.asarray(out["pair"], np.int64), "t_start_ms": np.asarray(out["t_start_ms"], np.float64),
            "t_end_ms": np.asarray(out["t_end_ms"], np.float64),
            "seat_a": np.asarray([pairs[k][0] for k in out["pair"]], dtype="<U20"), "seat_b": np.asarray([pairs[k][1] for k in out["pair"]], dtype="<U20"),
            "room": np.asarray([str(room["room"])] * n, dtype="<U16")}


def label_pair_windows(room: np.ndarray, seat_a: np.ndarray, seat_b: np.ndarray, t_start_ms: np.ndarray, t_end_ms: np.ndarray,
                       episodes: Sequence[dict], min_overlap: float = 0.5) -> np.ndarray:
    """``int8 [N]`` of ``NEGATIVE`` / ``POSITIVE`` / ``IGNORE`` (see the module docstring) for pair windows."""
    la = label_windows(room, seat_a, t_start_ms, t_end_ms, episodes, min_overlap)
    lb = label_windows(room, seat_b, t_start_ms, t_end_ms, episodes, min_overlap)
    out = np.full(len(room), NEGATIVE, dtype=np.int8)
    out[(la == IGNORE) | (lb == IGNORE)] = IGNORE
    out[(la == SUSPICIOUS) | (lb == SUSPICIOUS)] = POSITIVE
    return out


# --------------------------------------------------------------------------- geometry of a normalised pair
def head_gap(x: np.ndarray) -> np.ndarray:
    """Head-to-head distance per frame of normalised pairs ``[..., T, 2, 9, 3]`` in shoulder widths (NaN where a head is missing)."""
    ok = (x[..., 0, HEAD, 2] >= CONF_MIN) & (x[..., 1, HEAD, 2] >= CONF_MIN)
    d = np.linalg.norm(x[..., 1, HEAD, :2] - x[..., 0, HEAD, :2], axis=-1)
    return np.where(ok, d, np.nan)
