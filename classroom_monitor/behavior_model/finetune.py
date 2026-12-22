"""Fine-tune the NTU-pretrained skeleton GCN on the real demo rooms, and the metrics to judge it.

The NTU-only model trained on projected skeletons calls head-down writing a phone (a domain gap).
Fine-tuning mixes, in every batch, the synthetic training windows (so the NTU behaviours are not
forgotten) with real windows: real NORMAL -> ``NORMAL``, real SUSPICIOUS (leaning towards a
desk-mate) -> ``NEIGHBOUR_LEAN``.  Real windows are drawn with replacement, so they make up
``real_batch / (synth_batch + real_batch)`` of each batch (about 43% by default), and positives
are over-sampled inside the real part because they are rare (``pos_share``).

Optional head-pose input: three extra channels on the head joint (``model.head_channels``); the
synthetic windows carry none (zeros, valid = 0) and real ones randomly lose them, so the model
must also work without.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn

from classroom_monitor.behavior_model.model import (FEATURE_VERSION, HEAD_FEATURES, NUM_FEATURES, build_features, build_model,
                                                    count_parameters, expand_state)
from classroom_monitor.behavior_model.real_labels import NORMAL, SUSPICIOUS
from classroom_monitor.behavior_model.skeleton import GROUPS
from classroom_monitor.behavior_model.train import augment, confusion, metrics_from_confusion, predict_proba

NUM_CLASSES = len(GROUPS)
LEAN = GROUPS.index("NEIGHBOUR_LEAN")
HEAD_NOISE_DEG = 3.0
HEAD_DROP = 0.15  # share of real windows whose head pose is withheld during training


def target_classes(label: np.ndarray) -> np.ndarray:
    """Real window labels (``real_labels``) to group indices; IGNORE gives -1."""
    out = np.full(len(label), -1, dtype=np.int64)
    out[label == NORMAL] = GROUPS.index("NORMAL")
    out[label == SUSPICIOUS] = LEAN
    return out


def sampling_class_weights(synth_y: np.ndarray, real_y: np.ndarray, synth_batch: int, real_batch: int, pos_share: float) -> torch.Tensor:
    """Inverse-sqrt-frequency class weights of the *sampled* mixture (as ``train.class_weights``, but for the mix)."""
    p = np.zeros(NUM_CLASSES)
    tot = synth_batch + real_batch
    p += synth_batch / tot * np.bincount(synth_y, minlength=NUM_CLASSES) / max(len(synth_y), 1)
    has_pos = bool((real_y == LEAN).any())
    p[GROUPS.index("NORMAL")] += real_batch / tot * (1 - pos_share if has_pos else 1.0)
    if has_pos:
        p[LEAN] += real_batch / tot * pos_share
    w = np.where(p > 0, 1.0 / np.sqrt(np.maximum(p, 1e-12)), 0.0)
    return torch.tensor(w / w[p > 0].mean(), dtype=torch.float32)


def finetune(synth_x: np.ndarray, synth_y: np.ndarray, real_x: np.ndarray, real_head: np.ndarray, real_y: np.ndarray,
             init_ckpt: Union[Path, str], with_head: bool = False, epochs: int = 8, steps_per_epoch: int = 150,
             synth_batch: int = 128, real_batch: int = 96, pos_share: float = 0.35, lr: float = 5e-4,
             weight_decay: float = 1e-2, seed: int = 0, device: Optional[str] = None,
             val: Optional[Tuple[np.ndarray, np.ndarray]] = None, log: Callable[[str], None] = print) -> Tuple[nn.Module, Dict[str, object]]:
    """Fine-tune a copy of the NTU checkpoint; returns the final-epoch model (no model selection on any real data).

    ``synth_x`` / ``real_x`` are normalised windows ``[N, T, 9, 3]``, ``real_y`` group indices (-1 rows are dropped),
    ``real_head`` ``[N, T, 2]`` degrees with NaN.  ``val`` = (x, y) synthetic validation set, only for monitoring.
    """
    keep = real_y >= 0
    real_x, real_head, real_y = real_x[keep], real_head[keep], real_y[keep]
    if not len(real_x):
        raise ValueError("no real windows to fine-tune on")
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    model = build_model("gcn", num_classes=NUM_CLASSES, in_channels=NUM_FEATURES + (HEAD_FEATURES if with_head else 0))
    model.load_state_dict(expand_state(ck["state_dict"], model))
    model.to(dev)

    sx, sy = torch.as_tensor(synth_x).to(dev), torch.as_tensor(synth_y).to(dev)
    rx, rh, ry = torch.as_tensor(real_x).to(dev), torch.as_tensor(real_head).to(dev), torch.as_tensor(real_y).to(dev)
    pos, neg = np.flatnonzero(real_y == LEAN), np.flatnonzero(real_y != LEAN)
    n_pos = int(round(real_batch * pos_share)) if len(pos) else 0
    n_neg = real_batch - n_pos
    crit = nn.CrossEntropyLoss(weight=sampling_class_weights(synth_y, real_y, synth_batch, real_batch, pos_share).to(dev), label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total, pct_start=0.15, anneal_strategy="cos")
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    nan_head = torch.full((synth_batch, sx.shape[1], 2), float("nan"), device=dev)

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        run = 0.0
        for _ in range(steps_per_epoch):
            si = torch.randint(0, len(sx), (synth_batch,), device=dev)
            ri = torch.as_tensor(np.concatenate([rng.choice(pos, n_pos) if n_pos else np.zeros(0, int), rng.choice(neg, n_neg)]), device=dev)
            xb = augment(torch.cat([sx[si], rx[ri]]))
            yb = torch.cat([sy[si], ry[ri]])
            head = None
            if with_head:
                h = rh[ri] + torch.randn_like(rh[ri]) * HEAD_NOISE_DEG
                h[torch.rand(len(ri), device=dev) < HEAD_DROP] = float("nan")
                head = torch.cat([nan_head, h])
            with torch.autocast(dev.type, enabled=use_amp):
                loss = crit(model(build_features(xb, head, with_head)).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
        row: Dict[str, float] = {"epoch": epoch, "loss": run / steps_per_epoch}
        if val is not None and (epoch == epochs or epoch % 4 == 0):
            row["val_macro_f1"] = synth_macro_f1(model, val[0], val[1], dev, with_head)
        history.append(row)
        log("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
    config = {"arch": "gcn", "groups": list(GROUPS), "with_head": with_head, "epochs": epochs, "steps_per_epoch": steps_per_epoch,
              "synth_batch": synth_batch, "real_batch": real_batch, "pos_share": pos_share, "lr": lr, "weight_decay": weight_decay,
              "seed": seed, "params": count_parameters(model), "init": str(init_ckpt),
              "real_windows": {"normal": int((real_y == 0).sum()), "neighbour_lean": int(len(pos))}}
    return model.eval(), {"config": config, "history": history}


def save_checkpoint(model: nn.Module, config: Dict[str, object], path: Union[Path, str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, "config": config,
                "feature_version": FEATURE_VERSION}, path)


# --------------------------------------------------------------------------- evaluation
def synth_macro_f1(model: nn.Module, x: np.ndarray, y: np.ndarray, device: torch.device, with_head: bool = False) -> float:
    """Macro-F1 over the classes present in ``y`` (the six NTU groups); predicting NEIGHBOUR_LEAN counts as an error."""
    pred = predict_proba(model, x, device, with_head=with_head).argmax(1)
    return float(metrics_from_confusion(confusion(y, pred, model.head.out_features))["macro_f1"])


def false_alarm(probs: np.ndarray) -> Dict[str, float]:
    """Share of (real NORMAL) windows predicted as something else than NORMAL, and with P(NORMAL) < 0.5."""
    if not len(probs):
        return {"n": 0, "not_normal_argmax": float("nan"), "p_normal_below_half": float("nan")}
    return {"n": int(len(probs)), "not_normal_argmax": float((probs.argmax(1) != 0).mean()), "p_normal_below_half": float((probs[:, 0] < 0.5).mean())}


def roc_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a positive scores above a negative (ties count half), by ranks."""
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    # average ranks over ties
    bounds = np.flatnonzero(np.diff(sorted_v)) + 1
    starts, ends = np.r_[0, bounds], np.r_[bounds, len(allv)]
    for a, b in zip(starts, ends):
        ranks[order[a:b]] = (a + b + 1) / 2.0
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def recall_at_far(pos: np.ndarray, neg: np.ndarray, far: float = 0.02) -> Tuple[float, float]:
    """``(recall, threshold)`` at the lowest threshold with at most ``far`` of the negatives above it."""
    if not len(pos) or not len(neg):
        return float("nan"), float("nan")
    k = int(math.floor(far * len(neg)))
    thr = float(np.sort(neg)[::-1][k]) if k < len(neg) else float("-inf")  # strictly-above rule: <= k negatives exceed thr
    return float((pos > thr).mean()), thr


def alarm_scores(probs: np.ndarray) -> Dict[str, np.ndarray]:
    """The two window scores compared: any non-normal behaviour, and NEIGHBOUR_LEAN alone."""
    return {"one_minus_p_normal": 1.0 - probs[:, 0], "p_lean": probs[:, LEAN]}
