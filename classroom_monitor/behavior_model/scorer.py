"""Runtime behaviour scorer: per-seat ring buffers of the last window and one batched model call.

Not wired into the pipeline.  Per processed frame the caller gives ``update`` the COCO-17
keypoints (and optionally the head yaw / pitch) of every occupied seat; every ``stride`` frames
the scorer runs the model once over all seats whose last ``WINDOW`` frames are mostly occupied
and returns ``{seat: probabilities over groups}``.  Frames are expected at ``FPS`` (10 per second).

Input preparation is the same as for the training windows (``view.normalise``, ``model.build_features``)
but batched in torch (``normalise_batch``), so one call for ~40 seats costs a few milliseconds on a GPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple, Union

import numpy as np
import torch

from classroom_monitor.behavior_model.model import build_features, load_model
from classroom_monitor.behavior_model.skeleton import NUM_JOINTS, STRIDE, WINDOW, coco_to_vigil
from classroom_monitor.behavior_model.view import CONF_MIN, L_SHO, R_SHO

DEFAULT_CHECKPOINT = Path("data/behavior/checkpoints/gcn_demo.pt")
MAX_GRAPH_BATCH = 128  # larger batches run eagerly
MIN_OCCUPIED = 0.8  # share of the window's frames the seat must be occupied (as for the training windows)
Observation = Tuple[Optional[np.ndarray], Optional[Tuple[float, float]]]  # COCO [17, 3] (or None), (yaw, pitch) degrees (or None)


def _masked_median(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Median of ``values [B, N]`` over the ``valid [B, N]`` entries (mean of the two middle ones, as ``np.median``); 0 if none."""
    n = valid.sum(1)
    srt = torch.where(valid, values, torch.full_like(values, float("inf"))).sort(dim=1).values
    lo = ((n - 1) // 2).clamp(min=0)
    hi = (n // 2).clamp(min=0)
    last = values.shape[1] - 1
    med = (srt.gather(1, lo.clamp(max=last)[:, None]) + srt.gather(1, hi.clamp(max=last)[:, None]))[:, 0] / 2.0
    return torch.where(n > 0, med, torch.zeros_like(med))


def normalise_batch(x: torch.Tensor) -> torch.Tensor:
    """Batched ``view.normalise``: pixel windows ``[B, T, 9, 3]`` to the model input, same shape."""
    b, t = x.shape[:2]
    xy, conf = x[..., :2], x[..., 2]
    present = conf >= CONF_MIN
    sho_ok = present[:, :, L_SHO] & present[:, :, R_SHO]  # [B, T]
    mid = (xy[:, :, L_SHO] + xy[:, :, R_SHO]) / 2.0
    width = (xy[:, :, L_SHO] - xy[:, :, R_SHO]).norm(dim=-1)
    has_sho = sho_ok.any(1)
    # both shoulders seen: median mid-shoulder and width
    c_sho = torch.stack([_masked_median(mid[..., k], sho_ok) for k in (0, 1)], dim=-1)
    s_sho = _masked_median(width, sho_ok)
    # fallback: median of the present joints, half the larger extent
    flat = present.reshape(b, -1)
    pts = xy.reshape(b, -1, 2)
    c_pts = torch.stack([_masked_median(pts[..., k], flat) for k in (0, 1)], dim=-1)
    big = torch.finfo(x.dtype).max
    lo = torch.where(flat[..., None], pts, torch.full_like(pts, big)).amin(1)
    hi = torch.where(flat[..., None], pts, torch.full_like(pts, -big)).amax(1)
    s_pts = torch.where(flat.any(1), (hi - lo).amax(-1) * 0.5, torch.ones(b, device=x.device, dtype=x.dtype))
    centre = torch.where(has_sho[:, None], c_sho, c_pts)
    scale = torch.where(has_sho, s_sho, s_pts).clamp(min=1e-3)
    out = torch.where(present[..., None], (xy - centre[:, None, None]) / scale[:, None, None, None], torch.zeros_like(xy))
    return torch.cat([out, conf[..., None]], dim=-1)


class _Ring:
    """The last ``WINDOW`` frames of one seat."""

    def __init__(self) -> None:
        self.kp = np.zeros((WINDOW, NUM_JOINTS, 3), np.float32)
        self.head = np.full((WINDOW, 2), np.nan, np.float32)
        self.occ = np.zeros(WINDOW, bool)
        self.n = 0  # frames pushed so far

    def push(self, kp: Optional[np.ndarray], head: Optional[Tuple[float, float]]) -> None:
        i = self.n % WINDOW
        self.occ[i] = kp is not None
        self.kp[i] = 0.0 if kp is None else kp  # frames of an empty seat have confidence 0
        self.head[i] = np.nan if head is None else head
        self.n += 1

    def window(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        order = (self.n + np.arange(WINDOW)) % WINDOW  # oldest first
        return self.kp[order], self.head[order], self.occ[order]


class BehaviourScorer:
    """Group probabilities per seat from the last 3 s of its pose.

    ``update(frame)`` takes ``{seat: (coco_keypoints [17, 3] or None, (yaw, pitch) or None)}`` for the
    frame just processed (a seat missing from the mapping, or with ``None`` keypoints, is unoccupied for
    this frame) and returns the new probabilities every ``stride`` frames, else None.
    """

    def __init__(self, checkpoint: Union[Path, str] = DEFAULT_CHECKPOINT, device: Optional[str] = None, stride: int = STRIDE,
                 min_occupied: float = MIN_OCCUPIED, use_graph: bool = True) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.config = load_model(checkpoint, self.device)
        self.groups = tuple(self.config["groups"])
        self.with_head = bool(self.config["with_head"])
        self.stride, self.min_occupied = int(stride), float(min_occupied)
        self.use_graph = bool(use_graph)  # CUDA graphs (GPU only)
        self._graphs: Dict[int, tuple] = {}
        self.rings: Dict[str, _Ring] = {}
        self.frames = 0

    def reset(self, seat: Optional[str] = None) -> None:
        """Forget one seat (its occupant changed) or all of them."""
        if seat is None:
            self.rings.clear()
            self.frames = 0
        else:
            self.rings.pop(seat, None)

    def update(self, frame: Mapping[str, Observation]) -> Optional[Dict[str, np.ndarray]]:
        seats = [s for s, (kp, _) in frame.items() if kp is not None]
        coco = coco_to_vigil(np.stack([np.asarray(frame[s][0], np.float32) for s in seats])) if seats else np.zeros((0, NUM_JOINTS, 3), np.float32)
        converted = dict(zip(seats, coco))
        for seat in set(frame) | set(self.rings):
            ring = self.rings.get(seat)
            if ring is None:
                if seat not in converted:
                    continue  # nothing to remember about an empty, never seen seat
                ring = self.rings[seat] = _Ring()
            ring.push(converted.get(seat), frame[seat][1] if seat in frame and seat in converted else None)
        for seat in [s for s, r in self.rings.items() if r.n >= WINDOW and not r.occ.any()]:
            del self.rings[seat]  # empty for a whole window
        self.frames += 1
        return self.score() if self.frames % self.stride == 0 else None

    def score(self) -> Dict[str, np.ndarray]:
        """Probabilities of every seat whose buffer is full and mostly occupied, from the current buffers."""
        seats, kps, heads = [], [], []
        for seat, ring in self.rings.items():
            if ring.n < WINDOW:
                continue
            kp, head, occ = ring.window()
            if occ.mean() < self.min_occupied:
                continue
            seats.append(seat)
            kps.append(kp)
            heads.append(head)
        if not seats:
            return {}
        probs = self.run_batch(np.stack(kps), np.stack(heads))
        return {s: p for s, p in zip(seats, probs)}

    def _forward(self, x: torch.Tensor, head: Optional[torch.Tensor]) -> torch.Tensor:
        return torch.softmax(self.model(build_features(normalise_batch(x), head, self.with_head)).float(), dim=-1)

    def _graph(self, cap: int) -> Tuple[torch.cuda.CUDAGraph, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """CUDA graph of the whole forward pass (normalise, features, model) for a batch padded to ``cap`` windows.

        The network is tiny and launch-bound: replaying one graph is ~3x faster than ~200 small kernel launches.
        """
        if cap not in self._graphs:
            x = torch.zeros(cap, WINDOW, NUM_JOINTS, 3, device=self.device)
            h = torch.full((cap, WINDOW, 2), float("nan"), device=self.device) if self.with_head else None
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), torch.no_grad():
                for _ in range(3):
                    self._forward(x, h)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.no_grad():
                out = self._forward(x, h)
            self._graphs[cap] = (graph, x, h, out)
        return self._graphs[cap]

    @torch.no_grad()
    def run_batch(self, windows: np.ndarray, head: Optional[np.ndarray] = None) -> np.ndarray:
        """Pixel windows ``[B, WINDOW, 9, 3]`` (+ head ``[B, WINDOW, 2]``, NaN where unknown) to probabilities ``[B, len(groups)]``."""
        w = torch.from_numpy(np.ascontiguousarray(windows, dtype=np.float32))
        h = None
        if self.with_head:
            h = torch.full(w.shape[:2] + (2,), float("nan")) if head is None else torch.from_numpy(np.ascontiguousarray(head, dtype=np.float32))
        n = len(w)
        if self.device.type == "cuda" and self.use_graph and 0 < n <= MAX_GRAPH_BATCH:
            cap = max(8, 1 << (n - 1).bit_length())
            graph, gx, gh, out = self._graph(cap)
            gx.zero_()
            gx[:n].copy_(w, non_blocking=True)
            if gh is not None:
                gh.fill_(float("nan"))
                gh[:n].copy_(h, non_blocking=True)
            graph.replay()
            return out[:n].cpu().numpy()
        return self._forward(w.to(self.device), None if h is None else h.to(self.device)).cpu().numpy()

    def group_index(self, name: str) -> int:
        return self.groups.index(name)
