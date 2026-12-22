"""Train and evaluate the behaviour classifiers (``--arch gcn|gru``) on ``data/behavior``.

Windows are stored in pixels; they are normalised once (``view.normalise``) and the training
augmentation runs on the normalised pose, batched on the training device.  The model selected
is the one with the best validation macro-F1 (the groups are very unbalanced, accuracy hides it).
After training, the real exam windows are scored: they are nearly all normal behaviour, so the
share predicted as anything else is a false-alarm proxy.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from classroom_monitor.behavior_model.model import FEATURE_VERSION, build_features, build_model, count_parameters
from classroom_monitor.behavior_model.skeleton import GROUPS
from classroom_monitor.behavior_model.view import CONF_MIN, normalise

DATA_DIR = Path("data/behavior")
NUM_CLASSES = len(GROUPS)


def normalise_all(windows: np.ndarray) -> np.ndarray:
    return np.stack([normalise(w) for w in np.asarray(windows, dtype=np.float32)]).astype(np.float32)


class BehaviorDataset(Dataset):
    """A npz of pixel windows held in memory, normalised once; items are ``(normalised [T,9,3], label)``."""

    def __init__(self, path: Union[Path, str], with_labels: bool = True) -> None:
        d = np.load(path, allow_pickle=False)
        self.x = normalise_all(d["X"])
        self.y = d["y"].astype(np.int64) if with_labels and "y" in d.files else np.full(len(self.x), -1, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int) -> Tuple[np.ndarray, int]:
        return self.x[i], self.y[i]


def augment(x: torch.Tensor, gen: Optional[torch.Generator] = None, joint_drop: float = 0.1,
            max_rot_deg: float = 10.0, max_scale: float = 0.1, noise: float = 0.01) -> torch.Tensor:
    """Augment normalised windows ``[B, T, 9, 3]``: rotation, scale, Gaussian noise and joint dropout.

    Rotation and scale are one per window (the whole pose moves rigidly), joint dropout removes a
    joint for the entire window and noise is per point.  Missing joints stay at (0, 0, conf).
    """
    b, dev = x.shape[0], x.device
    gen_dev = gen if gen is not None and gen.device == dev else None

    def rand(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=gen_dev, device=dev)

    ang = (rand(b) * 2 - 1) * math.radians(max_rot_deg)
    sc = 1.0 + (rand(b) * 2 - 1) * max_scale
    c, s = (torch.cos(ang) * sc)[:, None, None], (torch.sin(ang) * sc)[:, None, None]
    xy, conf = x[..., :2], x[..., 2]
    present = (conf >= CONF_MIN).to(x.dtype)
    xy = torch.stack([c * xy[..., 0] - s * xy[..., 1], s * xy[..., 0] + c * xy[..., 1]], dim=-1)
    xy = xy + torch.randn(xy.shape, generator=gen_dev, device=dev) * noise
    present = present * (rand(b, 1, x.shape[2]) >= joint_drop).to(x.dtype)
    return torch.cat([xy * present[..., None], (conf * present)[..., None]], dim=-1)


# --------------------------------------------------------------------------- metrics
def confusion(y: np.ndarray, pred: np.ndarray, k: int = NUM_CLASSES) -> np.ndarray:
    m = np.zeros((k, k), dtype=np.int64)
    np.add.at(m, (y, pred), 1)
    return m  # rows = truth, columns = prediction


def metrics_from_confusion(cm: np.ndarray) -> Dict[str, object]:
    k = cm.shape[0]  # an older checkpoint has fewer classes than GROUPS
    tp = np.diag(cm).astype(np.float64)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    present = cm.sum(1) > 0  # a class absent from the set does not count in the macro average
    return {
        "per_class": {g: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(cm[i].sum())}
                      for i, g in enumerate(GROUPS[:k])},
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "confusion": cm.tolist(),
    }


def class_weights(y: np.ndarray, k: int = NUM_CLASSES) -> torch.Tensor:
    """Inverse square root of the class frequency, scaled to mean 1 over the classes present."""
    n = np.bincount(y, minlength=k).astype(np.float64)
    w = np.where(n > 0, 1.0 / np.sqrt(np.maximum(n, 1)), 0.0)
    return torch.tensor(w / w[n > 0].mean(), dtype=torch.float32)


@torch.no_grad()
def predict_proba(model: nn.Module, x: Union[np.ndarray, torch.Tensor], device: torch.device, batch: int = 1024,
                  head: Union[np.ndarray, torch.Tensor, None] = None, with_head: bool = False) -> np.ndarray:
    """Softmax of normalised windows ``[N, T, 9, 3]`` (``head`` ``[N, T, 2]`` when the model reads it)."""
    model.eval()
    x = torch.as_tensor(x)
    h = None if head is None else torch.as_tensor(head)
    out = []
    for i in range(0, len(x), batch):
        feats = build_features(x[i:i + batch].to(device), None if h is None else h[i:i + batch], with_head)
        out.append(torch.softmax(model(feats).float(), dim=-1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, NUM_CLASSES), dtype=np.float32)


def inference_ms(model: nn.Module, device: torch.device, num_frames: int = 30, repeat: int = 20) -> Dict[str, float]:
    """ms per batch of 64 windows on ``device`` (GPU if present) and per single window on the CPU."""
    def timed(dev: torch.device, n: int) -> float:
        m = model.to(dev).eval()
        x = build_features(torch.randn(n, num_frames, 9, 3, device=dev))
        with torch.no_grad():
            for _ in range(3):
                m(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(repeat):
                m(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        return (time.perf_counter() - t0) / repeat * 1000.0
    res = {"cpu_ms_per_window": timed(torch.device("cpu"), 1)}
    if device.type == "cuda":
        res["gpu_ms_per_batch64"] = timed(device, 64)
    else:
        res["cpu_ms_per_batch64"] = timed(torch.device("cpu"), 64)
    model.to(device)
    return res


# --------------------------------------------------------------------------- training
def train(arch: str, data_dir: Union[Path, str] = DATA_DIR, epochs: int = 30, batch_size: int = 256, lr: float = 2e-3,
          weight_decay: float = 1e-2, patience: int = 8, seed: int = 0, out_dir: Optional[Path] = None,
          device: Optional[str] = None) -> Dict[str, object]:
    data_dir = Path(data_dir)
    out_dir = Path(out_dir) if out_dir else data_dir
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_ds, val_ds = BehaviorDataset(data_dir / "train.npz"), BehaviorDataset(data_dir / "val.npz")
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=len(train_ds) > batch_size)
    model = build_model(arch).to(dev)
    params = count_parameters(model)
    weights = class_weights(train_ds.y).to(dev)
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=0.1, anneal_strategy="cos")
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"[{arch}] {len(train_ds)} train / {len(val_ds)} val windows, {params:,} parameters, device {dev}")

    best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        run, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            with torch.autocast(dev.type, enabled=use_amp):
                loss = crit(model(build_features(augment(xb))).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run, seen = run + loss.item() * len(yb), seen + len(yb)
        m = metrics_from_confusion(confusion(val_ds.y, predict_proba(model, val_ds.x, dev).argmax(1)))
        print(f"[{arch}] epoch {epoch:2d}  loss {run / seen:.4f}  val macro-F1 {m['macro_f1']:.4f}  acc {m['accuracy']:.4f}")
        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, stale = m["macro_f1"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                print(f"[{arch}] early stop (no gain for {patience} epochs)")
                break

    model.load_state_dict(best_state)
    val_metrics = metrics_from_confusion(confusion(val_ds.y, predict_proba(model, val_ds.x, dev).argmax(1)))
    config = {"arch": arch, "epochs": epochs, "batch_size": batch_size, "lr": lr, "weight_decay": weight_decay,
              "seed": seed, "groups": list(GROUPS), "best_epoch": best_epoch, "params": params}
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "config": config, "feature_version": FEATURE_VERSION}, ckpt_dir / f"{arch}.pt")
    report: Dict[str, object] = {"arch": arch, "feature_version": FEATURE_VERSION, "params": params, "best_epoch": best_epoch,
                                 "val": val_metrics, "inference": inference_ms(model, dev), "config": config}

    real = data_dir / "real_windows.npz"
    if real.exists():
        report["real"] = score_real(model, real, dev, out_dir / f"real_scores_{arch}.npz")
    (out_dir / f"report_{arch}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[{arch}] best epoch {best_epoch}  val macro-F1 {val_metrics['macro_f1']:.4f}  acc {val_metrics['accuracy']:.4f}  "
          f"inference {report['inference']}")
    return report


def score_real(model: nn.Module, path: Path, device: torch.device, out_path: Path) -> Dict[str, object]:
    """Softmax of every real window, saved; prints the predicted-group shares and the P(NORMAL) < 0.5 share."""
    d = np.load(path, allow_pickle=False)
    probs = predict_proba(model, normalise_all(d["X"]), device)
    extra = {k: d[k] for k in ("room", "seat_code", "t_start_ms") if k in d.files}
    np.savez_compressed(out_path, probs=probs, **extra)
    share = np.bincount(probs.argmax(1), minlength=NUM_CLASSES) / max(len(probs), 1)
    alarm = float((probs[:, 0] < 0.5).mean()) if len(probs) else 0.0
    res = {"num_windows": int(len(probs)), "predicted_share": {g: float(s) for g, s in zip(GROUPS, share)}, "p_normal_below_half": alarm}
    print("  real windows:", res["num_windows"], " predicted: " + ", ".join(f"{g} {s:.3f}" for g, s in zip(GROUPS, share)))
    print(f"  real windows with P(NORMAL) < 0.5 (false-alarm proxy): {alarm:.4f}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the VIGIL behaviour model")
    ap.add_argument("--arch", choices=("gcn", "gru"), required=True)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None, help="where checkpoints/reports go (default: data dir)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.arch, a.data_dir, a.epochs, a.batch_size, a.lr, patience=a.patience, seed=a.seed, out_dir=a.out_dir)


if __name__ == "__main__":
    main()
