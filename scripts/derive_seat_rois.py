"""Derive Seat ROIs from where the students actually sit, instead of drawing them by hand.

    venv/Scripts/python.exe scripts/derive_seat_rois.py --room CLASSROOM-03 --out data/behavior/roi_v2/classroom-03.json \
        --overlay <dir>            # old vs new overlay images

Recipe (the same for every seat, no per-seat constants):
1. Run the pose model over the video (every ``--step``-th frame) and keep each person's shoulder midpoint
   and shoulder width.
2. Cluster the shoulder midpoints over time.  A seated student stays put, so their cluster is present in
   most frames; people walking by are not.
3. Give each cluster the seat code of the existing seat whose polygon it falls in (codes and ground truth
   stay valid; seats nobody is found at keep their old polygon).
4. Build the polygon around the student from the robust medians: from above the head down to the desk in
   front of them, ``half_width`` shoulder widths either side of the shoulder midpoint.
5. Where two polygons overlap, each is clipped to its own side of the line midway between the two
   shoulder midpoints.
The database is only read.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(Path(tempfile.gettempdir()) / 'vigil-gt-scratch.db').as_posix()}")

SHOULDER_CONF = 0.5
PERSON_CONF = 0.3
# Head top above the nose, bottom (desk edge) below the shoulders, half width: all in shoulder widths
HEAD_ABOVE_NOSE = 0.7
DESK_BELOW_SHOULDERS = 1.5
HALF_WIDTH = 1.0
SAME_PERSON = 0.5      # shoulder midpoints closer than this many shoulder widths are one person
MIN_PRESENCE = 0.35    # a cluster must be found in this share of the analysed frames


def collect_people(video: Path, step: int, imgsz: int) -> Tuple[List[List[Tuple[float, float, float, float]]], Tuple[int, int]]:
    """Per analysed frame: (shoulder mid x, y, shoulder width, nose y or nan) of every person."""
    import cv2
    from classroom_monitor.detector import PoseClassroomDetector
    from classroom_monitor.demo.config import get_demo_config  # noqa: F401  (import cycle guard)
    from classroom_monitor.detector import pose_detector_for

    class _Cfg:
        pose_imgsz = imgsz
        pose_conf = 0.20

    detector = pose_detector_for(_Cfg(), allow_mock=False)
    detector.ensure_available()
    cap = cv2.VideoCapture(str(video))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    frames: List[List[Tuple[float, float, float, float]]] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx % step:
            continue
        people = []
        for det in detector.detect(frame, frame_index=idx):
            kp = det.keypoints
            if kp is None or len(kp) < 7 or det.confidence < PERSON_CONF or min(kp[5][2], kp[6][2]) < SHOULDER_CONF:
                continue
            width = float(np.hypot(kp[5][0] - kp[6][0], kp[5][1] - kp[6][1]))
            if width < 8.0:
                continue
            nose_y = float(kp[0][1]) if kp[0][2] >= SHOULDER_CONF else float("nan")
            people.append(((kp[5][0] + kp[6][0]) / 2.0, (kp[5][1] + kp[6][1]) / 2.0, width, nose_y))
        frames.append(people)
    cap.release()
    return frames, size


def cluster_students(frames: List[List[Tuple[float, float, float, float]]]) -> List[Dict[str, Any]]:
    """Stable positions: greedy clustering of shoulder midpoints, kept when present in most frames."""
    clusters: List[Dict[str, Any]] = []
    for t, people in enumerate(frames):
        for x, y, w, nose in people:
            best, best_d = None, 1e9
            for c in clusters:
                d = np.hypot(x - c["x"], y - c["y"]) / max(c["w"], 1.0)
                if d < best_d:
                    best, best_d = c, d
            if best is not None and best_d < SAME_PERSON:
                best["members"].append((t, x, y, w, nose))
                arr = np.array([m[1:4] for m in best["members"]])
                best["x"], best["y"], best["w"] = np.median(arr, axis=0)
            else:
                clusters.append({"x": x, "y": y, "w": w, "members": [(t, x, y, w, nose)]})
    out = []
    for c in clusters:
        frames_present = len({m[0] for m in c["members"]})
        presence = frames_present / max(len(frames), 1)
        if presence < MIN_PRESENCE:
            continue
        arr = np.array([m[1:5] for m in c["members"]])
        noses = arr[:, 3][np.isfinite(arr[:, 3])]
        out.append({
            "x": float(np.median(arr[:, 0])), "y": float(np.median(arr[:, 1])), "w": float(np.percentile(arr[:, 2], 75)),
            "nose_y": float(np.median(noses)) if len(noses) else float(np.median(arr[:, 1]) - 0.7 * np.median(arr[:, 2])),
            "presence": presence,
        })
    return out


def match_to_seats(clusters: List[Dict[str, Any]], old: Dict[str, np.ndarray]) -> Dict[str, Dict[str, Any]]:
    """One cluster per seat code: the cluster inside the old polygon (most present wins), else the nearest."""
    import cv2

    def inside(poly: np.ndarray, x: float, y: float) -> float:
        return float(cv2.pointPolygonTest(poly.astype(np.float32), (float(x), float(y)), True))

    candidates = []
    for ci, c in enumerate(clusters):
        for code, poly in old.items():
            d = inside(poly, c["x"], c["y"])
            if d >= 0:
                candidates.append((-c["presence"], -d, ci, code))
    chosen: Dict[str, Dict[str, Any]] = {}
    used: set = set()
    for _p, _d, ci, code in sorted(candidates):
        if code in chosen or ci in used:
            continue
        chosen[code] = clusters[ci]
        used.add(ci)
    return chosen


def clip_halfplane(poly: np.ndarray, point: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Keep the part of ``poly`` with (p - point) . normal >= 0 (Sutherland-Hodgman against one line)."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da, db = float(np.dot(a - point, normal)), float(np.dot(b - point, normal))
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            out.append(a + (b - a) * (da / (da - db)))
    return np.array(out) if len(out) >= 3 else poly


def build_polygons(chosen: Dict[str, Dict[str, Any]], frame_size: Tuple[int, int]) -> Dict[str, np.ndarray]:
    w_img, h_img = frame_size
    rects: Dict[str, np.ndarray] = {}
    for code, c in chosen.items():
        half = HALF_WIDTH * c["w"]
        top = c["nose_y"] - HEAD_ABOVE_NOSE * c["w"]
        bottom = c["y"] + DESK_BELOW_SHOULDERS * c["w"]
        x0, x1 = max(0.0, c["x"] - half), min(float(w_img), c["x"] + half)
        rects[code] = np.array([[x0, max(0.0, top)], [x1, max(0.0, top)], [x1, min(float(h_img), bottom)], [x0, min(float(h_img), bottom)]])
    out = dict(rects)
    codes = list(rects)
    for a in codes:
        for b in codes:
            if a == b:
                continue
            ca, cb = chosen[a], chosen[b]
            pa, pb = np.array([ca["x"], ca["y"]]), np.array([cb["x"], cb["y"]])
            # only neighbours whose rectangles overlap are clipped
            ra, rb = rects[a], rects[b]
            if ra[:, 0].max() <= rb[:, 0].min() or rb[:, 0].max() <= ra[:, 0].min() or ra[:, 1].max() <= rb[:, 1].min() or rb[:, 1].max() <= ra[:, 1].min():
                continue
            mid = (pa + pb) / 2.0
            normal = (pa - pb) / max(float(np.linalg.norm(pa - pb)), 1e-6)
            out[a] = clip_halfplane(out[a], mid, normal)
    return {k: np.round(v, 1) for k, v in out.items()}


def read_old_seats(db: Path, room: str) -> Tuple[Dict[str, np.ndarray], Path]:
    from classroom_monitor.behavior_model.seat_sequences import load_room_seats
    from classroom_monitor.demo.config import DEMO_PRESETS, get_demo_config

    preset = next(name for name, p in DEMO_PRESETS.items() if p["room_code"] == room)
    cfg = get_demo_config(preset)
    seats = load_room_seats(db, room, cfg.video_path)
    return {s["seat_code"]: np.array(s["polygon_json"], dtype=np.float32) for s in seats}, Path(cfg.video_path)


def draw_overlay(video: Path, old: Dict[str, np.ndarray], new: Dict[str, np.ndarray], times: List[float], out_dir: Path) -> List[Path]:
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    paths = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            continue
        for code, poly in old.items():
            cv2.polylines(frame, [poly.astype(np.int32)], True, (0, 0, 255), 2)
        for code, poly in new.items():
            cv2.polylines(frame, [poly.astype(np.int32)], True, (0, 255, 0), 3)
            cx, cy = poly.mean(axis=0)
            cv2.putText(frame, code[-2:], (int(cx) - 12, int(cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        p = out_dir / f"roi_old_red_new_green_t{int(t):02d}.jpg"
        cv2.imwrite(str(p), frame)
        paths.append(p)
    cap.release()
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--room", default="CLASSROOM-03")
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "vigil_proctoring.db")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--overlay", type=Path, default=None)
    ap.add_argument("--overlay-times", type=float, nargs="*", default=[5, 20, 27, 38])
    a = ap.parse_args()

    old, video = read_old_seats(a.db, a.room)
    frames, size = collect_people(video, a.step, a.imgsz)
    clusters = cluster_students(frames)
    chosen = match_to_seats(clusters, old)
    new = build_polygons(chosen, size)
    kept = sorted(set(old) - set(new))
    for code in kept:
        new[code] = old[code]
    result = {
        "room": a.room, "video": str(video), "frame_size": list(size), "analysed_frames": len(frames),
        "clusters": len(clusters), "seats_without_student_found": kept,
        "polygons": {k: np.asarray(v).tolist() for k, v in sorted(new.items())},
        "students": {k: {kk: round(vv, 1) for kk, vv in c.items()} for k, c in sorted(chosen.items())},
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{len(chosen)} of {len(old)} seats re-derived from {len(clusters)} stable students; no student found for: {kept}")
    if a.overlay:
        for p in draw_overlay(video, old, new, a.overlay_times, a.overlay):
            print("overlay", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
