"""Score a pipeline run against the demo ground truth (data/ground_truth/demo_classrooms_gt.json).

    venv/Scripts/python.exe scripts/eval_demo_gt.py                       # runs in data/behavior/gt/run_<room>/
    venv/Scripts/python.exe scripts/eval_demo_gt.py --runs data/demo_final # <runs>/<room>/events.json
    venv/Scripts/python.exe scripts/eval_demo_gt.py --prefix run_ --verbose

An incident (seat_code, behavior_start_ms .. max(first_seen_ms, last_seen_ms)) matches a GT episode of the
same seat when the intervals overlap with a 1 s tolerance.  UNSURE episodes are ignored both ways: an
incident that only touches UNSURE episodes is neither TP nor FP, and an UNSURE episode is never a FN.

  TP  incidents overlapping a SUSPICIOUS episode
  FP  incidents overlapping no SUSPICIOUS and no UNSURE episode (NORMAL or no GT at all)
  FN  SUSPICIOUS episodes no incident overlaps
  precision = TP / (TP + FP);  recall = covered SUSPICIOUS episodes / SUSPICIOUS episodes
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GT = ROOT / "data" / "ground_truth" / "demo_classrooms_gt.json"
DEFAULT_RUNS = ROOT / "data" / "behavior" / "gt"
TOL_S = 1.0


def load_incidents(path: Path) -> List[Dict[str, Any]]:
    out = []
    for e in json.loads(path.read_text(encoding="utf-8")):
        s = float(e["behavior_start_ms"]) / 1000.0
        t = max(float(e.get("first_seen_ms") or 0), float(e.get("last_seen_ms") or 0)) / 1000.0
        out.append({"seat_code": e["seat_code"], "start_s": s, "end_s": max(s, t), "title": e.get("title", "")})
    return out


def overlaps(inc: Dict[str, Any], gt: Dict[str, Any], tol: float = TOL_S) -> bool:
    return (inc["seat_code"] == gt["seat_code"]
            and inc["start_s"] <= gt["end_s"] + tol and inc["end_s"] >= gt["start_s"] - tol)


def score_room(incidents: List[Dict[str, Any]], gt: List[Dict[str, Any]], tol: float = TOL_S) -> Dict[str, Any]:
    susp = [g for g in gt if g["label"] == "SUSPICIOUS"]
    unsure = [g for g in gt if g["label"] == "UNSURE"]
    tp = fp = ignored = 0
    fp_list, hit = [], set()
    for inc in incidents:
        m = [i for i, g in enumerate(susp) if overlaps(inc, g, tol)]
        if m:
            tp += 1
            hit.update(m)
        elif any(overlaps(inc, g, tol) for g in unsure):
            ignored += 1
        else:
            fp += 1
            fp_list.append(inc)
    missed = [g for i, g in enumerate(susp) if i not in hit]
    return {"incidents": len(incidents), "TP": tp, "FP": fp, "ignored": ignored, "gt_suspicious": len(susp),
            "covered": len(hit), "FN": len(missed), "fp_list": fp_list, "fn_list": missed}


def ratio(a: float, b: float) -> Optional[float]:
    return a / b if b else None


def fmt(x: Optional[float]) -> str:
    return "  n/a" if x is None else f"{x:5.2f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", type=Path, default=DEFAULT_GT)
    ap.add_argument("--runs", type=Path, default=DEFAULT_RUNS, help="directory holding <prefix><room>/events.json")
    ap.add_argument("--prefix", default="run_", help="folder prefix before the room name (use '' for data/demo_final)")
    ap.add_argument("--tolerance", type=float, default=TOL_S)
    ap.add_argument("--verbose", action="store_true", help="list every FP incident and FN episode")
    ap.add_argument("--json", type=Path, default=None, help="also write the numbers here")
    a = ap.parse_args()

    gt_all = json.loads(a.gt.read_text(encoding="utf-8"))
    by_room: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for g in gt_all:
        by_room[g["room"]].append(g)

    total = {"incidents": 0, "TP": 0, "FP": 0, "ignored": 0, "gt_suspicious": 0, "covered": 0, "FN": 0}
    results = {}
    print(f"{'room':<14}{'inc':>4}{'TP':>4}{'FP':>4}{'FN':>4}{'ign':>4}{'GT+':>4}{'prec':>7}{'recall':>8}")
    for room in sorted(by_room):
        path = a.runs / f"{a.prefix}{room}" / "events.json"
        if not path.exists():
            print(f"{room:<14} (no {path})")
            continue
        r = score_room(load_incidents(path), by_room[room], a.tolerance)
        results[room] = {k: v for k, v in r.items() if k not in ("fp_list", "fn_list")}
        for k in total:
            total[k] += r[k]
        print(f"{room:<14}{r['incidents']:>4}{r['TP']:>4}{r['FP']:>4}{r['FN']:>4}{r['ignored']:>4}{r['gt_suspicious']:>4}"
              f"{fmt(ratio(r['TP'], r['TP'] + r['FP'])):>7}{fmt(ratio(r['covered'], r['gt_suspicious'])):>8}")
        if a.verbose:
            for i in r["fp_list"]:
                print(f"   FP {i['seat_code'][-2:]} {i['start_s']:.1f}-{i['end_s']:.1f}s {i['title']}")
            for g in r["fn_list"]:
                print(f"   FN {g['seat_code'][-2:]} {g['start_s']:.1f}-{g['end_s']:.1f}s {g['behaviour']}")
    print(f"{'TOTAL':<14}{total['incidents']:>4}{total['TP']:>4}{total['FP']:>4}{total['FN']:>4}{total['ignored']:>4}{total['gt_suspicious']:>4}"
          f"{fmt(ratio(total['TP'], total['TP'] + total['FP'])):>7}{fmt(ratio(total['covered'], total['gt_suspicious'])):>8}")
    if a.json:
        a.json.write_text(json.dumps({"rooms": results, "total": total}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
