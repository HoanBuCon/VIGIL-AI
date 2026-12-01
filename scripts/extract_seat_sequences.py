"""Extract per-seat skeleton + head-pose sequences of the classroom videos for the behaviour model.

Writes, under ``data/behavior/real/`` (gitignored):

* ``<room>.npz``       seat_codes, keypoints [S,T,9,3], head [S,T,2], state [S,T], t_ms [T]
* ``<room>_meta.json`` seat codes, polygons, frame size, fps, step, video path
* ``reviews.json``     the proctors' decisions on the incidents of these rooms (read-only DB access)

Run through the production pipeline (``SRSv2Pipeline``), so results match a normal run.

    venv/Scripts/python.exe scripts/extract_seat_sequences.py
    venv/Scripts/python.exe scripts/extract_seat_sequences.py --videos classroom-01 --max-frames 300
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Nothing in a run may write the real database: point the app's engine at a scratch file
os.environ.setdefault("DATABASE_URL", f"sqlite:///{(Path(tempfile.gettempdir()) / 'vigil-extract-scratch.db').as_posix()}")

DEFAULT_VIDEOS = ("classroom-01", "classroom-02", "classroom-03")
DEFAULT_DB = ROOT / "data" / "vigil_proctoring.db"
DEFAULT_OUT = ROOT / "data" / "behavior" / "real"


def room_code_of(preset: str) -> str:
    return preset.upper()


def _ms_to_s(value: Any) -> Optional[float]:
    return round(float(value) / 1000.0, 3) if value is not None else None


def export_reviews(db_path: Path, rooms: List[str]) -> List[Dict[str, Any]]:
    """Every proctor decision on an incident of ``rooms``, one dict per review (duplicates kept).

    Video times: the event's timestamp columns relative to the session start when set; else the
    incident metadata (``behavior_start_ms`` / ``first_seen_ms`` / ``last_seen_ms``).  Most
    stored incidents carry neither, so ``start_s`` etc. are then null.
    """
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        marks = ",".join("?" * len(rooms))
        rows = conn.execute(
            f"""SELECT r.room_code, s.seat_code, e.session_id, e.event_id, es.started_at AS session_started_at,
                       es.source_preset, e.behavior, e.primary_signal, e.primary_pattern, e.severity,
                       e.risk_score, e.start_timestamp, e.peak_timestamp, e.end_timestamp, e.created_at,
                       e.incident_metadata_json, v.decision, v.reason_code, v.reviewed_at
                FROM event_reviews v
                JOIN detection_events e ON e.id = v.event_id
                JOIN exam_rooms r ON r.id = e.room_id
                LEFT JOIN seats s ON s.id = e.seat_id
                JOIN exam_sessions es ON es.id = e.session_id
                WHERE r.room_code IN ({marks})
                ORDER BY r.room_code, e.session_id, e.created_at""",
            rooms,
        ).fetchall()
    finally:
        conn.close()

    import datetime as dt

    def parse(text: Optional[str]) -> Optional[dt.datetime]:
        return dt.datetime.fromisoformat(text) if text else None

    out: List[Dict[str, Any]] = []
    for r in rows:
        meta = json.loads(r["incident_metadata_json"]) if r["incident_metadata_json"] else {}
        started = parse(r["session_started_at"])
        start_s = peak_s = end_s = None
        if started is not None:
            offsets = [
                (parse(r[c]) - started).total_seconds() if r[c] else None
                for c in ("start_timestamp", "peak_timestamp", "end_timestamp")
            ]
            start_s, peak_s, end_s = offsets
        if start_s is None and meta:
            start_s = _ms_to_s(meta.get("behavior_start_ms"))
            peak_s = _ms_to_s(meta.get("first_seen_ms")) if peak_s is None else peak_s
            end_s = _ms_to_s(meta.get("last_seen_ms")) if end_s is None else end_s
        created = parse(r["created_at"])
        out.append({
            "room_code": r["room_code"],
            "seat_code": r["seat_code"],
            "session_id": r["session_id"],
            "event_id": r["event_id"],
            "source_preset": r["source_preset"],
            "behavior": r["behavior"],
            "primary_signal": r["primary_signal"],
            "primary_pattern": r["primary_pattern"],
            "severity": r["severity"],
            "risk_score": r["risk_score"],
            "start_s": start_s,
            "peak_s": peak_s,
            "end_s": end_s,
            "created_offset_s": round((created - started).total_seconds(), 1) if created and started else None,
            "decision": r["decision"],
            "reason_code": r["reason_code"],
            "reviewed_at": r["reviewed_at"],
        })
    return out


def save_sequences(seq: Any, out_dir: Path, name: str) -> Dict[str, Path]:
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / f"{name}.npz"
    meta = out_dir / f"{name}_meta.json"
    np.savez_compressed(npz, **seq.to_npz_arrays())
    meta.write_text(json.dumps(seq.meta(), indent=1), encoding="utf-8")
    return {"npz": npz, "meta": meta}


def summarize(seq: Any) -> Dict[str, Any]:
    """Coverage numbers for a quick sanity check of an extraction."""
    import numpy as np

    from classroom_monitor.behavior_model.seat_sequences import STATE_CODES
    from classroom_monitor.seat_manager import SeatState

    occupied = (seq.state == STATE_CODES[SeatState.OCCUPIED]) | (seq.state == STATE_CODES[SeatState.MULTIPLE_PERSON])
    has_kp = seq.keypoints[..., 2].max(axis=-1) > 0
    wrists = (seq.keypoints[:, :, 5, 2] > 0.3) & (seq.keypoints[:, :, 6, 2] > 0.3)
    head = ~np.isnan(seq.head[..., 0])
    any_data = has_kp.any(axis=1)
    return {
        "seats": len(seq.seat_codes),
        "frames": seq.num_frames,
        "seats_with_data": int(any_data.sum()),
        "mean_occupied_fraction": round(float(occupied.mean()), 3),
        "mean_occupied_fraction_of_seats_with_data": round(float(occupied[any_data].mean()), 3) if any_data.any() else 0.0,
        "both_wrists_conf_gt_0.3_when_occupied": round(float(wrists[occupied].mean()), 3) if occupied.any() else 0.0,
        "head_sample_when_occupied": round(float(head[occupied].mean()), 3) if occupied.any() else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", nargs="+", default=list(DEFAULT_VIDEOS), help="demo presets to process")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="proctoring DB (opened read-only)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--fps", type=float, default=10.0, help="sampling rate of the sequences")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many source frames (smoke test)")
    parser.add_argument("--skip-reviews", action="store_true")
    args = parser.parse_args()

    from classroom_monitor.behavior_model.seat_sequences import extract_video_sequences

    args.out.mkdir(parents=True, exist_ok=True)
    if not args.skip_reviews:
        reviews = export_reviews(args.db, [room_code_of(v) for v in args.videos])
        (args.out / "reviews.json").write_text(json.dumps(reviews, indent=1), encoding="utf-8")
        print(f"reviews.json: {len(reviews)} reviews")

    for preset in args.videos:
        started = time.perf_counter()
        last = [0.0]

        def progress(n: int) -> None:
            if time.perf_counter() - last[0] > 10:
                last[0] = time.perf_counter()
                print(f"  {preset}: {n} frames analysed", flush=True)

        seq = extract_video_sequences(preset, args.db, target_fps=args.fps, max_frames=args.max_frames, progress=progress)
        files = save_sequences(seq, args.out, preset)
        elapsed = time.perf_counter() - started
        stats = summarize(seq)
        print(json.dumps({"video": preset, "seconds": round(elapsed, 1), **stats,
                          "npz_kb": round(files["npz"].stat().st_size / 1024, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
