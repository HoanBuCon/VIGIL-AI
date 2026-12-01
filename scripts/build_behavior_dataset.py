"""Build the behaviour-model datasets: train.npz, val.npz (synthetic, from NTU) and real_windows.npz."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from classroom_monitor.behavior_model.dataset import ViewSampler, build_split, real_windows
from classroom_monitor.behavior_model.ntu_source import load_ntu_cache
from classroom_monitor.behavior_model.skeleton import GROUPS
from classroom_monitor.behavior_model.view import NoiseModel
from classroom_monitor.behavior_model.view_fit import load_views

OUT = Path("data/behavior")
REAL = [OUT / "real" / f"classroom-0{i}.npz" for i in (1, 2, 3)]


def _report(name: str, y: np.ndarray, path: Path) -> None:
    counts = {g: int((y == i).sum()) for i, g in enumerate(GROUPS)}
    print(f"{name}: N={len(y)} {counts} -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--train-views", type=int, default=4)
    ap.add_argument("--val-views", type=int, default=2)
    args = ap.parse_args()

    t0 = time.time()
    cache = load_ntu_cache()
    seats, _ = load_views(OUT / "seat_views.json")
    sampler = ViewSampler(seats)
    noise = NoiseModel.load(OUT / "noise_model.json")
    for name, mask, k, augment, seed in (("train", cache.is_train, args.train_views, True, args.seed),
                                          ("val", ~cache.is_train, args.val_views, False, args.seed + 1)):
        ws = build_split(cache, np.flatnonzero(mask), sampler, noise, k, augment, seed)
        path = OUT / f"{name}.npz"
        ws.save(path)
        _report(name, ws.y, path)
        print(f"  {time.time() - t0:.0f} s elapsed")
    rw = real_windows(REAL)
    path = OUT / "real_windows.npz"
    np.savez_compressed(path, **rw)
    print(f"real_windows: N={len(rw['X'])} per room {dict(zip(*np.unique(rw['room'], return_counts=True)))} -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
