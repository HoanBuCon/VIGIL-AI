"""Desk-mate pair model: pairs, labels, calibration of the synthetic leans, protocols a / b / c.

    venv/Scripts/python.exe scripts/behavior_pair_eval.py --info          # pairs, label counts, calibration, realism figure
    venv/Scripts/python.exe scripts/behavior_pair_eval.py --protocols a,b # evaluation tables
    venv/Scripts/python.exe scripts/behavior_pair_eval.py --protocols c   # demo model on everything

a. cross-room: train on rooms 01 + 02 (real negatives + synthetic leans), test on the real pairs of room 03.  The
   threshold gives <= 2% false alarms on held-out negative pairs of rooms 01 + 02 (chosen without room 03).
b. leave-one-pair-out in room 03: as a, plus the real positives and negatives of the other room-03 pairs.
c. one model on everything: ``checkpoints/pair_demo.pt``, ``report_pair_demo.json``, ``real_scores_pair_demo.npz``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from classroom_monitor.behavior_model.pair import (NEGATIVE, POSITIVE, find_pairs, head_gap, label_pair_windows, load_room, normalise_pairs,
                                                   pair_windows)
from classroom_monitor.behavior_model.pair_model import save_pair_checkpoint
from classroom_monitor.behavior_model.pair_synth import LeanConfig, lean_pairs
from classroom_monitor.behavior_model.pair_train import (distance_scores, episode_recall, pr_auc, predict_pair, recall_at_far, roc_auc, train_pair)
from classroom_monitor.behavior_model.real_labels import GT_PATH, PAIRS, load_episodes, seat_number
from classroom_monitor.behavior_model.skeleton import BONES

DATA = Path("data/behavior")
TEST_ROOM = "classroom-03"
TRAIN_ROOMS = ("classroom-01", "classroom-02")
FAR = 0.02


class Data:
    """Normalised pair windows of the three demo rooms with their labels."""

    def __init__(self, data: Path) -> None:
        eps = load_episodes(GT_PATH)
        self.episodes = eps
        cols: Dict[str, List[np.ndarray]] = {k: [] for k in ("X", "room", "seat_a", "seat_b", "t_start_ms", "t_end_ms", "pid")}
        self.pairs: Dict[str, List[Tuple[str, str]]] = {}
        self.raw: Dict[str, Dict[str, np.ndarray]] = {}
        for r in (1, 2, 3):
            room = load_room(data / "real" / f"classroom-0{r}.npz")
            pairs = find_pairs(room["polygons"])
            self.pairs[room["room"]] = pairs
            w = pair_windows(room, pairs)
            for k in ("room", "seat_a", "seat_b", "t_start_ms", "t_end_ms"):
                cols[k].append(w[k])
            cols["X"].append(normalise_pairs(w["X"]))
            cols["pid"].append(r * 100 + w["pair"])
        for k, v in cols.items():
            setattr(self, k, np.concatenate(v))
        self.label = label_pair_windows(self.room, self.seat_a, self.seat_b, self.t_start_ms, self.t_end_ms, eps)
        # the pair's own typical head gap (median over its whole video), for the ratio baseline
        gap = np.nanmean(head_gap(self.X), axis=1)
        self.pair_ref = np.zeros(len(gap))
        for p in np.unique(self.pid):
            m = self.pid == p
            self.pair_ref[m] = np.nanmedian(gap[m])

    def room_mask(self, rooms: Sequence[str]) -> np.ndarray:
        return np.isin(self.room, rooms)

    def gt_pair_ids(self) -> List[int]:
        """Pair id (``pid``) of each ``PAIRS`` entry of room 03, -1 if the pair was not found."""
        out = []
        for a, b in PAIRS:
            hit = [100 * 3 + k for k, (sa, sb) in enumerate(self.pairs[TEST_ROOM]) if {seat_number(sa), seat_number(sb)} == {a, b}]
            out.append(hit[0] if hit else -1)
        return out


# --------------------------------------------------------------------------- info
def info(d: Data, out_dir: Path) -> Dict[str, object]:
    rep: Dict[str, object] = {"pairs": {r: [[a[-2:], b[-2:]] for a, b in p] for r, p in d.pairs.items()}}
    ids = d.gt_pair_ids()
    rep["room03_gt_pairs_found"] = {f"{a:02d}/{b:02d}": bool(i >= 0) for (a, b), i in zip(PAIRS, ids)}
    rep["pairs_with_windows"] = {r: int(len(np.unique(d.pid[d.room == r]))) for r in d.pairs}
    rep["label_counts"] = {r: {n: int(((d.room == r) & (d.label == k)).sum()) for k, n in ((NEGATIVE, "negative"), (POSITIVE, "positive"), (2, "ignore"))} for r in d.pairs}
    print(json.dumps(rep, indent=1))

    # calibration: real head-to-head distance in shoulder widths, and the lean generator's, aggregate only
    gap_mean = np.nanmean(head_gap(d.X), axis=1)
    gap_min = np.nanmin(head_gap(d.X), axis=1)
    m3 = d.room == TEST_ROOM
    stats: Dict[str, object] = {}
    for name, m in (("room03_negative", m3 & (d.label == NEGATIVE)), ("room03_positive", m3 & (d.label == POSITIVE)), ("rooms01_02_negative", d.room_mask(TRAIN_ROOMS) & (d.label == NEGATIVE))):
        stats[name] = {"n": int(m.sum()), "window_mean_gap_pctl_10_50_90": np.nanpercentile(gap_mean[m], [10, 50, 90]).round(2).tolist(),
                       "window_min_gap_pctl_10_50_90": np.nanpercentile(gap_min[m], [10, 50, 90]).round(2).tolist()}
    ratios = []
    for p in np.unique(d.pid[m3]):
        pos, neg = (d.pid == p) & (d.label == POSITIVE), (d.pid == p) & (d.label == NEGATIVE)
        if pos.sum() >= 5 and neg.sum() >= 5:
            ratios.append({"pair": int(p - 300), "negatives": int(neg.sum()), "positives": int(pos.sum()),
                           "gap_ratio_pos_over_neg": float(np.nanmedian(gap_mean[pos]) / np.nanmedian(gap_mean[neg]))})
    stats["room03_pair_gap_ratio_positive_over_negative"] = ratios
    rng = np.random.default_rng(0)
    base = d.X[d.room_mask(TRAIN_ROOMS) & (d.label == NEGATIVE)]
    sel = base[rng.choice(len(base), 600)]
    leans, meta = lean_pairs(sel, rng)
    g0, g1 = np.nanmean(head_gap(sel), 1), np.nanmean(head_gap(leans), 1)
    stats["synthetic_gap_ratio_lean_over_original_pctl_10_50_90"] = np.nanpercentile(g1 / g0, [10, 50, 90]).round(2).tolist()
    stats["synthetic_window_mean_gap_pctl_10_50_90"] = np.nanpercentile(g1, [10, 50, 90]).round(2).tolist()
    stats["synthetic_leaner_share_both"] = float(meta["leaner"].all(1).mean())
    rep["calibration"] = stats
    print(json.dumps(stats, indent=1))
    realism_figure(d, out_dir / "pair_leans_realism.png")
    (out_dir / "report_pair_info.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def draw_pair(ax, w: np.ndarray, frames: Sequence[int], title: str) -> None:
    """Skeletons of a normalised pair window at ``frames``, later frames darker; person 0 blue, person 1 orange."""
    for fi, f in enumerate(frames):
        alpha = 0.25 + 0.75 * fi / max(len(frames) - 1, 1)
        for p, col in enumerate(("tab:blue", "tab:orange")):
            j, ok = w[f, p, :, :2], w[f, p, :, 2] >= 0.3
            for a, b in BONES:
                if ok[a] and ok[b]:
                    ax.plot([j[a, 0], j[b, 0]], [j[a, 1], j[b, 1]], color=col, alpha=alpha, lw=1.2)
            ax.scatter(j[ok, 0], j[ok, 1], s=5, color=col, alpha=alpha)
            if ok[0]:
                ax.scatter([j[0, 0]], [j[0, 1]], s=38, facecolors="none", edgecolors=col, alpha=alpha)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(3.4, -2.0)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=7)
    ax.tick_params(labelsize=5)


def realism_figure(d: Data, path: Path, cols: int = 4) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(3)
    m3 = d.room == TEST_ROOM
    base = d.X[d.room_mask(TRAIN_ROOMS) & (d.label == NEGATIVE)]
    syn_src = base[rng.choice(len(base), 64, replace=False)]
    syn, _ = lean_pairs(syn_src, rng)
    syn_gap = np.nanmean(head_gap(syn), 1) / np.nanmean(head_gap(syn_src), 1)
    pick_syn = np.argsort(syn_gap)[np.linspace(4, 56, cols).astype(int)]  # from strong to mild leans
    ids = [i for i in d.gt_pair_ids() if i >= 0]

    def pick(label: int) -> List[int]:
        out = []
        for p in (ids * 2)[:cols]:
            idx = np.flatnonzero(m3 & (d.pid == p) & (d.label == label))
            if len(idx):
                out.append(int(idx[len(idx) // 2 if label == POSITIVE else len(idx) // 4]))
        return out

    rows = [("synthetic lean (from a room 01/02 negative)", [syn[i] for i in pick_syn], ["gap %.2f of original" % syn_gap[i] for i in pick_syn]),
            ("real room-03 positive", [d.X[i] for i in pick(POSITIVE)], [f"{d.seat_a[i][-2:]}/{d.seat_b[i][-2:]} t={d.t_start_ms[i] / 1000:.0f}s" for i in pick(POSITIVE)]),
            ("real room-03 negative", [d.X[i] for i in pick(NEGATIVE)], [f"{d.seat_a[i][-2:]}/{d.seat_b[i][-2:]} t={d.t_start_ms[i] / 1000:.0f}s" for i in pick(NEGATIVE)])]
    fig, axes = plt.subplots(len(rows) + 1, cols, figsize=(3.0 * cols, 2.9 * (len(rows) + 1)))
    for r, (name, wins, titles) in enumerate(rows):
        for c in range(cols):
            ax = axes[r, c]
            if c < len(wins):
                draw_pair(ax, wins[c], (0, 14, 29), f"{name}\n{titles[c]}" if c == 0 else titles[c])
            else:
                ax.axis("off")
    # head-to-head distance over the window (30 random windows of each kind)
    axg = axes[len(rows)]
    gaps = {"synthetic lean": head_gap(syn), "real positive": head_gap(d.X[m3 & (d.label == POSITIVE)]), "real negative": head_gap(d.X[m3 & (d.label == NEGATIVE)])}
    cols_c = {"synthetic lean": "tab:blue", "real positive": "tab:red", "real negative": "tab:gray"}
    for c in range(cols):
        axg[c].axis("off")
    ax = fig.add_subplot(len(rows) + 1, 1, len(rows) + 1)
    for k, g in gaps.items():
        for i in rng.choice(len(g), min(30, len(g)), replace=False):
            ax.plot(g[i], color=cols_c[k], alpha=0.25, lw=0.8)
        ax.plot(np.nanmedian(g, 0), color=cols_c[k], lw=2.5, label=f"{k} (median of {len(g)})")
    ax.set_xlabel("frame of the window (10 fps)")
    ax.set_ylabel("head-to-head distance, shoulder widths")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("figure ->", path)


# --------------------------------------------------------------------------- protocols
def split_pairs(d: Data, seed: int, share: float = 0.25) -> np.ndarray:
    """Pair ids of rooms 01 + 02 held out as validation negatives."""
    ids = np.unique(d.pid[d.room_mask(TRAIN_ROOMS)])
    rng = np.random.default_rng(1000 + seed)
    return rng.choice(ids, int(round(share * len(ids))), replace=False)


def evaluate(d: Data, test: np.ndarray, score: np.ndarray, thr: float) -> Dict[str, object]:
    """Window metrics on ``test`` (mask over all windows; IGNORE excluded) with a given threshold."""
    pos, neg = test & (d.label == POSITIVE), test & (d.label == NEGATIVE)
    sp, sn = score[pos], score[neg]
    rec_oracle, thr_oracle = recall_at_far(sp, sn, FAR)
    ep = episode_recall(d.episodes, TEST_ROOM, d.seat_a[test], d.seat_b[test], d.t_start_ms[test], d.t_end_ms[test], score[test], thr)
    ep.pop("detail")
    return {"n_pos": int(pos.sum()), "n_neg": int(neg.sum()), "auc": roc_auc(sp, sn), "pr_auc": pr_auc(sp, sn), "prevalence": float(pos.sum() / max(pos.sum() + neg.sum(), 1)),
            "threshold": float(thr), "recall": float((sp > thr).mean()), "false_alarm": float((sn > thr).mean()),
            "episode_recall": ep["recall"], "episodes_detected": ep["detected"], "episodes_evaluable": ep["evaluable"],
            "recall_at_oracle_2pct_far_room03": rec_oracle}


def baselines(d: Data, neg_val: np.ndarray, test: np.ndarray) -> Dict[str, object]:
    """Head-to-head distance below a threshold; threshold from the same validation negatives as the network."""
    out: Dict[str, object] = {}
    for mode in ("mean", "min", "ratio"):
        score = distance_scores(d.X, d.pair_ref, mode)
        _, thr = recall_at_far(score[neg_val], score[neg_val], FAR)  # only the threshold is used
        out[mode] = evaluate(d, test, score, thr)
    return out


def protocol_a(d: Data, archs: Sequence[str], seeds: int, steps: int, device: str) -> Dict[str, object]:
    out: Dict[str, object] = {}
    train_m = d.room_mask(TRAIN_ROOMS) & (d.label == NEGATIVE)
    test = d.room == TEST_ROOM
    for arch in archs:
        runs = []
        for seed in range(seeds):
            val_ids = split_pairs(d, seed)
            val_m = train_m & np.isin(d.pid, val_ids)
            tr_m = train_m & ~np.isin(d.pid, val_ids)
            rng = np.random.default_rng(2000 + seed)
            vs = d.X[val_m][rng.choice(val_m.sum(), min(300, val_m.sum()), replace=False)]
            t0 = time.time()
            model, tinfo = train_pair(arch, d.X[tr_m], steps=steps, seed=seed, device=device, val=(d.X[val_m], lean_pairs(vs, rng)[0]), log=lambda s: None)
            score = predict_pair(model, d.X, torch.device(device))
            rec_val, thr = recall_at_far(score[val_m], score[val_m], FAR)  # threshold only
            row = evaluate(d, test, score, thr)
            row.update(seed=seed, val_pairs=int(len(val_ids)), val_negatives=int(val_m.sum()), train_negatives=int(tr_m.sum()),
                       val_far_check=float((score[val_m] > thr).mean()), seconds=round(time.time() - t0, 1),
                       synthetic_val_recall=float((predict_pair(model, lean_pairs(vs, np.random.default_rng(5))[0], torch.device(device)) > thr).mean()))
            runs.append(row)
            print(f"[a {arch} seed {seed}] auc {row['auc']:.3f} pr {row['pr_auc']:.3f} recall {row['recall']:.3f} fa {row['false_alarm']:.3f} "
                  f"episodes {row['episodes_detected']}/{row['episodes_evaluable']}  synth-val recall {row['synthetic_val_recall']:.2f}  ({row['seconds']}s)")
        out[arch] = {"runs": runs, "mean": mean_rows(runs)}
    base_runs = []
    for seed in range(seeds):
        val_m = d.room_mask(TRAIN_ROOMS) & (d.label == NEGATIVE) & np.isin(d.pid, split_pairs(d, seed))
        base_runs.append(baselines(d, val_m, test))
    out["distance_baseline"] = {m: {"runs": [r[m] for r in base_runs], "mean": mean_rows([r[m] for r in base_runs])} for m in ("mean", "min", "ratio")}
    for m in ("mean", "min", "ratio"):
        b = out["distance_baseline"][m]["mean"]
        print(f"[a baseline distance-{m}] auc {b['auc']:.3f} pr {b['pr_auc']:.3f} recall {b['recall']:.3f} fa {b['false_alarm']:.3f} episodes {b['episodes_detected']:.1f}/{b['episodes_evaluable']:.0f}")
    return out


def mean_rows(rows: Sequence[Dict[str, object]]) -> Dict[str, float]:
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and k not in ("seed",)]
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys} | {f"{k}_std": float(np.nanstd([r[k] for r in rows])) for k in ("auc", "pr_auc", "recall", "false_alarm", "episode_recall")}


def folds(d: Data) -> List[List[int]]:
    """Room-03 pair ids in five folds: the GT pairs one each, the other pairs spread round-robin."""
    gt = [i for i in d.gt_pair_ids() if i >= 0]
    rest = [p for p in np.unique(d.pid[d.room == TEST_ROOM]).tolist() if p not in gt]
    fs = [[g] for g in gt]
    for k, p in enumerate(rest):
        fs[k % len(fs)].append(p)
    return fs


def protocol_b(d: Data, archs: Sequence[str], steps: int, device: str, real_share: float = 0.25) -> Dict[str, object]:
    train12 = d.room_mask(TRAIN_ROOMS) & (d.label == NEGATIVE)
    val_ids = split_pairs(d, 0)
    val_m = train12 & np.isin(d.pid, val_ids)
    base_m = train12 & ~np.isin(d.pid, val_ids)
    m3 = d.room == TEST_ROOM
    out: Dict[str, object] = {}
    fold_list = folds(d)
    for arch in archs:
        score = np.full(len(d.X), np.nan)
        thr_val = []
        for k, held in enumerate(fold_list):
            held_m = np.isin(d.pid, held)
            tr_neg = base_m | (m3 & ~held_m & (d.label == NEGATIVE))
            tr_pos = m3 & ~held_m & (d.label == POSITIVE)
            model, _ = train_pair(arch, d.X[tr_neg], d.X[tr_pos], steps=steps, seed=k, device=device, real_share=real_share, log=lambda s: None)
            score[held_m] = predict_pair(model, d.X[held_m], torch.device(device))
            val_score = predict_pair(model, d.X[val_m], torch.device(device))
            thr_val.append(float(recall_at_far(val_score, val_score, FAR)[1]))
            print(f"[b {arch} fold {k}] held pairs {[int(h - 300) for h in held]} thr {thr_val[-1]:.3f}")
        test = m3 & np.isfinite(score)
        per_fold_thr = np.full(len(d.X), np.nan)
        for held, t in zip(fold_list, thr_val):
            per_fold_thr[np.isin(d.pid, held)] = t
        thr = float(np.mean(thr_val))
        res = evaluate(d, test, score, thr)
        # per-fold thresholds (each fold's own model, rooms 01 + 02 validation negatives)
        pos, neg = test & (d.label == POSITIVE), test & (d.label == NEGATIVE)
        res["recall_fold_thresholds"] = float((score[pos] > per_fold_thr[pos]).mean())
        res["false_alarm_fold_thresholds"] = float((score[neg] > per_fold_thr[neg]).mean())
        res["fold_thresholds"] = thr_val
        res["per_pair"] = {f"{int(p - 300):02d}": {"auc": roc_auc(score[test & (d.pid == p) & (d.label == POSITIVE)], score[test & (d.pid == p) & (d.label == NEGATIVE)])}
                           for p in np.unique(d.pid[test])}
        out[arch] = res
        print(f"[b {arch}] auc {res['auc']:.3f} pr {res['pr_auc']:.3f} recall {res['recall']:.3f} fa {res['false_alarm']:.3f} (fold thr: {res['recall_fold_thresholds']:.3f} / {res['false_alarm_fold_thresholds']:.3f}) "
              f"episodes {res['episodes_detected']}/{res['episodes_evaluable']}  oracle recall@2%FA {res['recall_at_oracle_2pct_far_room03']:.3f}")
    out["distance_baseline"] = {}
    for m in ("mean", "ratio"):
        sc = distance_scores(d.X, d.pair_ref, m)
        out["distance_baseline"][m] = evaluate(d, m3, sc, recall_at_far(sc[val_m], sc[val_m], FAR)[1])
    return out


def protocol_c(d: Data, arch: str, steps: int, device: str, out_dir: Path, thr: float) -> Dict[str, object]:
    neg_m = d.label == NEGATIVE
    pos_m = d.label == POSITIVE
    model, tinfo = train_pair(arch, d.X[neg_m], d.X[pos_m], steps=steps, seed=0, device=device)
    cfg = dict(tinfo["config"], purpose="demo model: every real negative of the three rooms, their synthetic leans and the real room-03 positives",
               threshold=thr, threshold_source="mean over the protocol-b folds of the 2% false-alarm threshold on held-out rooms 01+02 negatives", window=30, stride=5)
    save_pair_checkpoint(model, cfg, out_dir / "checkpoints" / "pair_demo.pt")
    score = predict_pair(model, d.X, torch.device(device))
    np.savez_compressed(out_dir / "real_scores_pair_demo.npz", score=score, room=d.room, seat_a=d.seat_a, seat_b=d.seat_b, t_start_ms=d.t_start_ms,
                        t_end_ms=d.t_end_ms, label=d.label, threshold=thr)
    res: Dict[str, object] = {"config": cfg, "history": tinfo["history"], "in_sample": True, "threshold": thr}
    for r in sorted(set(d.room)):
        m = d.room == r
        res[f"in_sample_{r}"] = {"windows_above_threshold_share": float((score[m & (d.label != 2)] > thr).mean()),
                                 "negatives_false_alarm": float((score[m & neg_m] > thr).mean()),
                                 "positives_recall": float((score[m & pos_m] > thr).mean()) if (m & pos_m).any() else None}
    from classroom_monitor.behavior_model.pair_scorer import time_scorer
    res["scorer_timing"] = time_scorer(out_dir / "checkpoints" / "pair_demo.pt", pairs=20)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--protocols", default="")
    ap.add_argument("--archs", default="gru,gcn")
    ap.add_argument("--final-arch", default="gru")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=None, help="demo threshold for protocol c (default: from the protocol-b report)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = Data(a.data_dir)
    archs = a.archs.split(",")
    if a.info:
        info(d, a.data_dir)
    for proto in [p for p in a.protocols.split(",") if p]:
        t0 = time.time()
        if proto == "a":
            rep = protocol_a(d, archs, a.seeds, a.steps, device)
        elif proto == "b":
            rep = protocol_b(d, archs, a.steps, device)
        elif proto == "c":
            thr = a.threshold
            if thr is None:
                thr = float(np.mean(json.loads((a.data_dir / "report_pair_b.json").read_text())[a.final_arch]["fold_thresholds"]))
            rep = protocol_c(d, a.final_arch, a.steps, device, a.data_dir, thr)
        else:
            raise SystemExit(f"unknown protocol {proto}")
        name = {"a": "report_pair_a.json", "b": "report_pair_b.json", "c": "report_pair_demo.json"}[proto]
        (a.data_dir / name).write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
        print(f"protocol {proto} done in {time.time() - t0:.0f}s -> {name}")


if __name__ == "__main__":
    main()
