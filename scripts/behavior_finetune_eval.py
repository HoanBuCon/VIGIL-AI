"""Fine-tune the NTU GCN on the real demo rooms and evaluate it (protocols a, b, c of the task).

    venv/Scripts/python.exe scripts/behavior_finetune_eval.py            # everything, both head-pose variants
    venv/Scripts/python.exe scripts/behavior_finetune_eval.py --quick    # tiny smoke run

a. leave-one-room-out: train on real windows of two rooms, share of the third room's real NORMAL
   windows predicted not-NORMAL (false alarms).
b. cross-validation over desk-mate pairs of room 03 (train 3 pairs, test the other 2, all 10
   combinations): ROC-AUC on window level and recall at <= 2% false alarms on held-out NORMAL windows.
c. one model on everything: ``gcn_demo.pt``, ``report_gcn_demo.json``, ``real_scores_gcn_demo.npz``
   (its scores on the training windows are in-sample, not an evaluation).
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from classroom_monitor.behavior_model.finetune import (LEAN, alarm_scores, false_alarm, finetune, recall_at_far, roc_auc,
                                                       save_checkpoint, synth_macro_f1, target_classes)
from classroom_monitor.behavior_model.model import load_model
from classroom_monitor.behavior_model.real_labels import (GT_PATH, IGNORE, LABEL_NAMES, NORMAL, PAIRS, SUSPICIOUS, count_labels,
                                                          label_windows, load_episodes, pair_index)
from classroom_monitor.behavior_model.skeleton import GROUPS
from classroom_monitor.behavior_model.train import normalise_all, predict_proba

DATA = Path("data/behavior")
TEST_ROOM = "classroom-03"


class Run:
    """Everything fine-tuning needs, loaded once."""

    def __init__(self, data: Path, quick: bool, device: str) -> None:
        self.data, self.quick, self.device = data, quick, torch.device(device)
        t0 = time.time()
        tr, va = np.load(data / "train.npz"), np.load(data / "val.npz")
        n_tr, n_va = (4000, 2000) if quick else (len(tr["y"]), len(va["y"]))
        self.sx, self.sy = normalise_all(tr["X"][:n_tr]), tr["y"][:n_tr].astype(np.int64)
        self.vx, self.vy = normalise_all(va["X"][:n_va]), va["y"][:n_va].astype(np.int64)
        real = np.load(data / "real_windows.npz")
        self.room, self.seat, self.t0, self.t1 = real["room"], real["seat_code"], real["t_start_ms"], real["t_end_ms"]
        self.rx, self.rh = normalise_all(real["X"]), real["head"].astype(np.float32)
        self.label = label_windows(self.room, self.seat, self.t0, self.t1, load_episodes(GT_PATH))
        self.pair = pair_index(self.room, self.seat)
        self.y = target_classes(self.label)
        print(f"loaded in {time.time() - t0:.0f}s: {len(self.sx)} synth train, {len(self.vx)} synth val, {len(self.rx)} real windows")

    def fit(self, train_mask: np.ndarray, with_head: bool, seed: int = 0):
        kw = dict(epochs=2, steps_per_epoch=20) if self.quick else {}
        y = np.where(train_mask, self.y, -1)
        return finetune(self.sx, self.sy, self.rx, self.rh, y, self.data / "checkpoints" / "gcn.pt", with_head=with_head, seed=seed,
                        device=str(self.device), val=(self.vx, self.vy), **kw)

    def probs(self, model, mask: np.ndarray, with_head: bool) -> np.ndarray:
        return predict_proba(model, self.rx[mask], self.device, head=self.rh[mask] if with_head else None, with_head=with_head)


def protocol_a(run: Run, with_head: bool) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for room in sorted(set(run.room)):
        train = (run.room != room)
        model, _ = run.fit(train, with_head)
        test = (run.room == room) & (run.label == NORMAL)
        res = false_alarm(run.probs(model, test, with_head))
        res["train_positives"] = int(((run.y == LEAN) & train).sum())
        res["synth_val_macro_f1"] = synth_macro_f1(model, run.vx, run.vy, run.device, with_head)
        out[room] = res
        print(f"[a head={with_head}] test {room}: {res}")
    return out


def protocol_b(run: Run, with_head: bool) -> Dict[str, object]:
    rooms3 = run.room == TEST_ROOM
    rows: List[Dict[str, object]] = []
    pooled = {k: ([], []) for k in ("one_minus_p_normal", "p_lean")}
    for test_pairs in itertools.combinations(range(len(PAIRS)), 2):
        test_seat = np.isin(run.pair, test_pairs)  # windows of the desk-mates held out (any label)
        model, _ = run.fit(~test_seat, with_head)
        pos_m, neg_m = test_seat & (run.label == SUSPICIOUS), test_seat & (run.label == NORMAL)
        probs_pos, probs_neg = run.probs(model, pos_m, with_head), run.probs(model, neg_m, with_head)
        row: Dict[str, object] = {"test_pairs": [list(PAIRS[p]) for p in test_pairs], "n_pos": int(pos_m.sum()), "n_neg": int(neg_m.sum()),
                                  "false_alarm_argmax": false_alarm(probs_neg)["not_normal_argmax"],
                                  "recall_argmax_not_normal": float((probs_pos.argmax(1) != 0).mean())}
        for name in pooled:
            sp, sn = alarm_scores(probs_pos)[name], alarm_scores(probs_neg)[name]
            rec, thr = recall_at_far(sp, sn, 0.02)
            row[name] = {"auc": roc_auc(sp, sn), "recall_at_2pct_far": rec, "threshold": thr}
            pooled[name][0].append(sp)
            pooled[name][1].append(sn)
        rows.append(row)
        print(f"[b head={with_head}] test pairs {row['test_pairs']}: " + ", ".join(f"{n} auc {row[n]['auc']:.3f} rec@2% {row[n]['recall_at_2pct_far']:.3f}" for n in pooled))
    summary: Dict[str, object] = {}
    for name, (sp, sn) in pooled.items():
        aucs = np.array([r[name]["auc"] for r in rows])
        recs = np.array([r[name]["recall_at_2pct_far"] for r in rows])
        p_all, n_all = np.concatenate(sp), np.concatenate(sn)
        rec_p, thr_p = recall_at_far(p_all, n_all, 0.02)
        summary[name] = {"auc_mean": float(aucs.mean()), "auc_std": float(aucs.std()), "auc_min": float(aucs.min()),
                         "recall_at_2pct_far_mean": float(recs.mean()), "recall_at_2pct_far_std": float(recs.std()),
                         "pooled_auc": roc_auc(p_all, n_all), "pooled_recall_at_2pct_far": rec_p, "pooled_threshold": thr_p}
    summary["false_alarm_argmax_mean"] = float(np.mean([r["false_alarm_argmax"] for r in rows]))
    summary["recall_argmax_not_normal_mean"] = float(np.mean([r["recall_argmax_not_normal"] for r in rows]))
    return {"folds": rows, "summary": summary}


def baseline(run: Run) -> Dict[str, object]:
    """The NTU-only model (no real data): its alarms on the same windows."""
    model, _ = load_model(run.data / "checkpoints" / "gcn.pt", run.device)
    probs = predict_proba(model, run.rx, run.device)
    out: Dict[str, object] = {"false_alarm_per_room": {r: false_alarm(probs[(run.room == r) & (run.label == NORMAL)]) for r in sorted(set(run.room))}}
    pos, neg = (run.label == SUSPICIOUS), (run.room == TEST_ROOM) & (run.label == NORMAL)
    sp, sn = 1 - probs[pos, 0], 1 - probs[neg, 0]
    rec, _ = recall_at_far(sp, sn, 0.02)
    out["room03_auc_one_minus_p_normal"], out["room03_recall_at_2pct_far"] = roc_auc(sp, sn), rec
    return out


def protocol_c(run: Run, with_head: bool, out_dir: Path) -> Dict[str, object]:
    model, info = run.fit(np.ones(len(run.y), bool), with_head)
    cfg = dict(info["config"], purpose="demo model: fine-tuned on every real NORMAL / SUSPICIOUS window of the three demo rooms")
    save_checkpoint(model, cfg, out_dir / "checkpoints" / "gcn_demo.pt")
    allm = np.ones(len(run.y), bool)
    probs = run.probs(model, allm, with_head)
    np.savez_compressed(out_dir / "real_scores_gcn_demo.npz", probs=probs, room=run.room, seat_code=run.seat, t_start_ms=run.t0,
                        t_end_ms=run.t1, label=run.label, groups=np.array(GROUPS))
    shares = {g: float(s) for g, s in zip(GROUPS, np.bincount(probs.argmax(1), minlength=len(GROUPS)) / len(probs))}
    res: Dict[str, object] = {"config": cfg, "history": info["history"], "in_sample": True,
                              "synth_val_macro_f1": synth_macro_f1(model, run.vx, run.vy, run.device, with_head),
                              "predicted_share_all_real_windows": shares}
    for r in sorted(set(run.room)):
        res[f"false_alarm_in_sample_{r}"] = false_alarm(probs[(run.room == r) & (run.label == NORMAL)])
    res["recall_in_sample_suspicious"] = float((probs[run.label == SUSPICIOUS].argmax(1) == LEAN).mean())
    from classroom_monitor.behavior_model.train import inference_ms
    res["inference"] = inference_ms(model, run.device) if not with_head else None
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--quick", action="store_true", help="tiny smoke run (not for numbers)")
    ap.add_argument("--head", choices=("both", "no", "yes"), default="both", help="head-pose input channels in protocols a/b")
    ap.add_argument("--final-head", choices=("auto", "no", "yes"), default="auto")
    ap.add_argument("--skip", default="", help="comma list of protocols to skip: a,b,c")
    a = ap.parse_args()
    out_dir = a.out_dir or a.data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = set(a.skip.split(","))
    run = Run(a.data_dir, a.quick, "cuda" if torch.cuda.is_available() else "cpu")

    counts = count_labels(run.room, run.label)
    print("real window labels:", json.dumps(counts))
    report: Dict[str, object] = {"labels": counts, "label_names": list(LABEL_NAMES), "baseline_ntu_only": baseline(run), "variants": {}}
    variants = {"both": (False, True), "no": (False,), "yes": (True,)}[a.head]
    for wh in variants:
        v: Dict[str, object] = {}
        if "a" not in skip:
            v["protocol_a"] = protocol_a(run, wh)
        if "b" not in skip:
            v["protocol_b"] = protocol_b(run, wh)
        report["variants"]["head" if wh else "no_head"] = v
        (out_dir / "report_finetune_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    final_head = a.final_head == "yes"
    if a.final_head == "auto":
        final_head = pick_head(report)
    report["final_with_head"] = final_head
    if "c" not in skip:
        report["protocol_c"] = protocol_c(run, final_head, out_dir)
        (out_dir / "report_gcn_demo.json").write_text(json.dumps(report["protocol_c"], indent=2), encoding="utf-8")
    (out_dir / "report_finetune_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def pick_head(report: Dict[str, object]) -> bool:
    """Use head-pose channels only if they clearly help the held-out pairs and do not add false alarms."""
    v = report["variants"]
    if "head" not in v or "no_head" not in v or "protocol_b" not in v["head"] or "protocol_b" not in v["no_head"]:
        return False
    sb = {k: v[k]["protocol_b"]["summary"]["one_minus_p_normal"] for k in v}
    fa = {k: v[k]["protocol_b"]["summary"]["false_alarm_argmax_mean"] for k in v}
    return sb["head"]["recall_at_2pct_far_mean"] > sb["no_head"]["recall_at_2pct_far_mean"] + 0.03 and fa["head"] <= fa["no_head"] + 0.01


if __name__ == "__main__":
    main()
