"""Golden snapshots that guard the behaviour-preserving refactor (tasks/plan.md, Phase 0).

    venv/Scripts/python.exe scripts/refactor_golden.py capture [classroom|one|all]   # write tests/golden/*.json
    venv/Scripts/python.exe scripts/refactor_golden.py check   [classroom|one|all]   # re-run, diff, exit 1 on mismatch

classroom  run_demo_scratch full-frame (stride 1, preset imgsz) on classroom-01/02/03 and classroom-03 with the
           Seat ROIs of CLASSROOM-03-V2; incidents normalised + TP/FP/FN from eval_demo_gt.  ~1 min (rooms run in parallel).
one        VIGIL One engine (GazeAnalyzer + EventDetector) over fixed local videos on the video clock.
Scratch DBs and output go to a temp directory; data/*.db and data/demo_runs are never written.
Options: --rooms classroom-01 classroom-03@CLASSROOM-03-V2 (subset), --jobs N, --keep DIR (keep run output).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "tests" / "golden"
CLASSROOM_JSON = GOLDEN_DIR / "classroom.json"
ONE_JSON = GOLDEN_DIR / "one.json"
GT_PATH = ROOT / "data" / "ground_truth" / "demo_classrooms_gt.json"
PAIR_CKPT = ROOT / "data" / "behavior" / "checkpoints" / "pair_demo.pt"
PAIR_ENV = "VIGIL_PAIR_MODEL"

# variant name -> (preset, seats-room or None)
CLASSROOM_VARIANTS = {
    "classroom-01": ("classroom-01", None),
    "classroom-02": ("classroom-02", None),
    "classroom-03": ("classroom-03", None),
    "classroom-03@CLASSROOM-03-V2": ("classroom-03", "CLASSROOM-03-V2"),
}
# Fixed frame sources for VIGIL One (local only: videos are gitignored). (name, path, max frames)
ONE_SOURCES = [
    ("left_turn_case", ".qa/left_turn_case.avi", 120),
    ("acceptance_event_A", "data/acceptance_verification/event_A/verification.mp4", 211),
]
ONE_SAMPLE_EVERY = 5
FLOAT_TOL = 2e-4


def _pair_state() -> Dict[str, Any]:
    env = os.environ.get(PAIR_ENV, "").strip().lower()
    if env in ("0", "false", "off", "no"):
        enabled = False
    elif env in ("1", "true", "on", "yes"):
        enabled = PAIR_CKPT.exists()
    else:
        enabled = PAIR_CKPT.exists()
    return {"checkpoint_present": PAIR_CKPT.exists(), "env": os.environ.get(PAIR_ENV), "enabled": enabled}


# ---------------------------------------------------------------- classroom
def _worker(preset: str, seats_room: str | None, out: str, db: str) -> int:
    """Child process: run_demo_scratch.main() with its own scratch DB."""
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT))
    import run_demo_scratch as m  # sets DATABASE_URL to the shared scratch DB at import
    os.environ["DATABASE_URL"] = f"sqlite:///{Path(db).as_posix()}"
    argv = ["run_demo_scratch.py", "--videos", preset, "--out", out, "--tag", "g"]
    if seats_room:
        argv += ["--seats-room", seats_room]
    sys.argv = argv
    return m.main()


def _run_classroom(variants: List[str], base: Path, jobs: int) -> Dict[str, Path]:
    dirs = {}
    pending = list(variants)
    running: List[tuple] = []
    failed = []
    while pending or running:
        while pending and len(running) < jobs:
            v = pending.pop(0)
            preset, seats_room = CLASSROOM_VARIANTS[v]
            out = base / v.replace("@", "_at_")
            out.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", preset, seats_room or "-", str(out), str(base / f"{out.name}.db")]
            log = open(base / f"{out.name}.log", "w")
            running.append((v, subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log))
            dirs[v] = out / f"g_{preset}"
            print(f"  started {v}", flush=True)
        for item in list(running):
            if item[1].poll() is not None:
                running.remove(item)
                item[2].close()
                print(f"  finished {item[0]} (exit {item[1].returncode})", flush=True)
                if item[1].returncode != 0:
                    failed.append(item[0])
        if running:
            time.sleep(1.0)
    if failed:
        raise SystemExit(f"run failed for {failed}; see logs in {base}")
    return dirs


def _normalise_incidents(events_json: Path) -> List[Dict[str, Any]]:
    rows = []
    for e in json.loads(events_json.read_text(encoding="utf-8")):
        rows.append({
            "seat": e["seat_code"],
            "type": e.get("title", ""),
            "start_ms": round(float(e["behavior_start_ms"]), 1),
            "end_ms": round(max(float(e.get("first_seen_ms") or 0), float(e.get("last_seen_ms") or 0)), 1),
            "peak_risk": round(float(e.get("peak_risk_score") or 0), 1),
            "severity": e.get("severity", ""),
            "occurrences": int(e.get("occurrence_count") or 0),
        })
    rows.sort(key=lambda r: (r["seat"], r["type"], r["start_ms"], r["end_ms"], r["peak_risk"]))
    return rows


def capture_classroom(variants: List[str], jobs: int, keep: Path | None) -> Dict[str, Any]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_demo_gt as ev
    gt_all = json.loads(GT_PATH.read_text(encoding="utf-8"))
    base = keep or Path(tempfile.mkdtemp(prefix="vigil-golden-"))
    base.mkdir(parents=True, exist_ok=True)
    print(f"classroom: running {len(variants)} variant(s) in {base}", flush=True)
    dirs = _run_classroom(variants, base, jobs)
    rooms = {}
    for v in variants:
        preset = CLASSROOM_VARIANTS[v][0]
        events = dirs[v] / "events.json"
        inc = _normalise_incidents(events)
        gt = [g for g in gt_all if g["room"] == preset]
        r = ev.score_room(ev.load_incidents(events), gt)
        summ = json.loads((dirs[v] / "demo_summary.json").read_text(encoding="utf-8"))
        rooms[v] = {"episodes": {"total": summ.get("total_canonical_episodes"), "by_type": summ.get("episodes_by_type"),
                                 "patterns": summ.get("total_detected_patterns")},
                    "incidents": inc,
                    "gt": {k: r[k] for k in ("incidents", "TP", "FP", "FN", "ignored", "gt_suspicious", "covered")}}
    return {"schema": 1, "pair_model": _pair_state(), "stride": 1, "pose_imgsz": "preset", "rooms": rooms}


def _inc_key(r):
    return (r["seat"], r["type"], r["start_ms"], r["end_ms"], r["peak_risk"], r["severity"], r["occurrences"])


def diff_classroom(old: Dict[str, Any], new: Dict[str, Any], only: List[str]) -> List[str]:
    out = []
    if old.get("pair_model", {}).get("enabled") != new["pair_model"]["enabled"]:
        out.append(f"pair model enabled: golden={old.get('pair_model', {}).get('enabled')} now={new['pair_model']['enabled']}")
    for v in only:
        if v not in old["rooms"]:
            out.append(f"[{v}] missing from golden")
            continue
        o, n = old["rooms"][v], new["rooms"][v]
        for k in o["gt"]:
            if o["gt"][k] != n["gt"][k]:
                out.append(f"[{v}] GT {k}: {o['gt'][k]} -> {n['gt'][k]}")
        if o.get("episodes") != n["episodes"]:
            out.append(f"[{v}] episodes/patterns: {o.get('episodes')} -> {n['episodes']}")
        oi, ni = [_inc_key(r) for r in o["incidents"]], [_inc_key(r) for r in n["incidents"]]
        removed = [k for k in oi if k not in ni]
        added = [k for k in ni if k not in oi]
        for k in list(removed):  # same seat+type = a changed incident
            m = next((a for a in added if a[:2] == k[:2]), None)
            if m:
                removed.remove(k)
                added.remove(m)
                out.append(f"[{v}] CHANGED {k[0][-2:]} {k[1]}: start/end/peak/sev/occ {k[2:]} -> {m[2:]}")
        out += [f"[{v}] REMOVED {k[0][-2:]} {k[1]} {k[2]}-{k[3]}ms peak {k[4]} {k[5]} x{k[6]}" for k in removed]
        out += [f"[{v}] ADDED   {k[0][-2:]} {k[1]} {k[2]}-{k[3]}ms peak {k[4]} {k[5]} x{k[6]}" for k in added]
    return out


# ---------------------------------------------------------------- VIGIL One
def _r(x: float, n: int = 4) -> float:
    return round(float(x), n) + 0.0


def capture_one() -> Dict[str, Any]:
    import cv2
    sys.path.insert(0, str(ROOT))
    from exam_monitor.engine import GazeAnalyzer
    from exam_monitor.events import EventDetector

    out: Dict[str, Any] = {"schema": 1, "sources": {}}
    for name, rel, limit in ONE_SOURCES:
        path = ROOT / rel
        if not path.exists():
            out["sources"][name] = {"path": rel, "missing": True}
            continue
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        analyzer = GazeAnalyzer(frame_clock=True, object_every=max(1, round(fps / 2.5)))
        analyzer.begin_calibration()
        detector = EventDetector()
        dirs: List[str] = []
        samples, events = [], []
        i = 0
        while i < limit:
            ok, frame = cap.read()
            if not ok:
                break
            ts = i / fps
            res = analyzer.analyze(frame, ts)
            dirs.append(f"{res.direction}/{res.head_direction}/{res.eye_direction}/f{res.face_count}p{res.person_count}"
                        f"{'T' if res.is_talking else ''}{'H' if res.tracking_held else ''}{'O' if res.eyes_outside_zone else ''}")
            if i % ONE_SAMPLE_EVERY == 0:
                samples.append({"i": i, "yaw": _r(res.yaw), "pitch": _r(res.pitch), "roll": _r(res.roll),
                                "eye_x": _r(res.eye_gaze_x), "eye_y": _r(res.eye_gaze_y), "zone": _r(res.eye_zone_score),
                                "conf": _r(res.confidence), "talk": _r(res.talking_score), "mouth": _r(res.mouth_openness),
                                "calibrated": bool(res.calibrated), "objects": sorted(res.suspicious_objects)})
            for e in detector.update(res, "GOLDEN", now=ts):
                events.append({"at_frame": i, "type": e.event_type.name, "severity": getattr(e.severity, "name", str(e.severity)),
                               "duration_s": _r(e.duration_seconds, 2), "confidence": _r(e.confidence, 3), "reason": e.reason})
            i += 1
        cap.release()
        analyzer.close()
        rle, last = [], None
        for d in dirs:  # run-length encode the per-frame state
            if rle and last == d:
                rle[-1][1] += 1
            else:
                rle.append([d, 1])
            last = d
        out["sources"][name] = {"path": rel, "frames": i, "fps": _r(fps, 3), "backend": analyzer.backend_name,
                                "calibrated_at_end": bool(analyzer.calibrated),
                                "states_rle": rle, "samples": samples, "events": events}
    return out


def _cmp(a: Any, b: Any, path: str, diffs: List[str]) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(f"{path}.{k}: {'missing in golden' if k not in a else 'missing now'}")
            else:
                _cmp(a[k], b[k], f"{path}.{k}", diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} -> {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _cmp(x, y, f"{path}[{i}]", diffs)
    elif isinstance(a, float) and isinstance(b, (int, float)) and not isinstance(b, bool):
        if abs(a - b) > FLOAT_TOL:
            diffs.append(f"{path}: {a} -> {b}")
    elif a != b:
        diffs.append(f"{path}: {a!r} -> {b!r}")


def diff_one(old: Dict[str, Any], new: Dict[str, Any]) -> List[str]:
    diffs: List[str] = []
    for name, o in old["sources"].items():
        n = new["sources"].get(name)
        if o.get("missing") or (n or {}).get("missing"):
            diffs.append(f"[{name}] source video missing here; not compared") if (n or {}).get("missing") else None
            continue
        _cmp(o, n, f"[{name}]", diffs)
    return diffs[:60]


# ---------------------------------------------------------------- CLI
def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        return _worker(sys.argv[2], None if sys.argv[3] == "-" else sys.argv[3], sys.argv[4], sys.argv[5])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["capture", "check"])
    ap.add_argument("target", nargs="?", default="all", choices=["classroom", "one", "all"])
    ap.add_argument("--rooms", nargs="+", choices=list(CLASSROOM_VARIANTS), default=list(CLASSROOM_VARIANTS))
    ap.add_argument("--jobs", type=int, default=4, help="parallel classroom runs")
    ap.add_argument("--keep", type=Path, default=None, help="keep run output here (default: temp dir)")
    a = ap.parse_args()
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    status = 0
    if a.target in ("classroom", "all"):
        new = capture_classroom(a.rooms, a.jobs, a.keep)
        if a.command == "capture":
            old = json.loads(CLASSROOM_JSON.read_text(encoding="utf-8")) if CLASSROOM_JSON.exists() else None
            if old and set(a.rooms) != set(CLASSROOM_VARIANTS):  # partial capture: keep the other rooms
                old["rooms"].update(new["rooms"])
                old["pair_model"] = new["pair_model"]
                new = old
            CLASSROOM_JSON.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"classroom golden written: {CLASSROOM_JSON.relative_to(ROOT)}  pair_model={new['pair_model']}")
            for v, r in new["rooms"].items():
                print(f"  {v:<30} incidents={len(r['incidents']):>3}  {r['gt']}")
        else:
            old = json.loads(CLASSROOM_JSON.read_text(encoding="utf-8"))
            d = diff_classroom(old, new, a.rooms)
            print("classroom: MATCH" if not d else "classroom: MISMATCH\n  " + "\n  ".join(d))
            status |= bool(d)
    if a.target in ("one", "all"):
        new = capture_one()
        if a.command == "capture":
            ONE_JSON.write_text(json.dumps(new, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"one golden written: {ONE_JSON.relative_to(ROOT)}")
            for n, s in new["sources"].items():
                print(f"  {n}: " + ("MISSING VIDEO" if s.get("missing") else f"frames={s['frames']} events={[e['type'] for e in s['events']]}"))
        else:
            old = json.loads(ONE_JSON.read_text(encoding="utf-8"))
            d = diff_one(old, new)
            print("one: MATCH" if not d else "one: MISMATCH\n  " + "\n  ".join(d))
            status |= bool(d)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
