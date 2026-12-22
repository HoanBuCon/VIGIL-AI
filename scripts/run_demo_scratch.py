"""Run the production demo pipeline on demo videos with a scratch DB; outputs under data/behavior/gt/run_<room>/.

    venv/Scripts/python.exe scripts/run_demo_scratch.py [--videos classroom-01 ...] [--out data/behavior/gt] [--tag run]
Seats are read read-only from data/vigil_proctoring.db; the real DB is never written.
"""
from __future__ import annotations
import argparse, json, os, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = f"sqlite:///{(Path(tempfile.gettempdir()) / 'vigil-gt-scratch.db').as_posix()}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=["classroom-01", "classroom-02", "classroom-03"])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "behavior" / "gt")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "vigil_proctoring.db")
    ap.add_argument("--seats-room", default=None, help="take the Seat ROIs of this room code (a copy of the video's room, same seat codes) instead of the video's own room")
    ap.add_argument("--evidence", action="store_true")
    ap.add_argument("--pose-imgsz", type=int, default=None, help="override the pose input size (default: the preset's)")
    a = ap.parse_args()
    from classroom_monitor.behavior_model.seat_sequences import load_room_seats
    from classroom_monitor.demo.config import get_demo_config
    from classroom_monitor.demo.runner import run_demo_pipeline
    times = {}
    for preset in a.videos:
        base = get_demo_config(preset)
        seats = load_room_seats(a.db, a.seats_room or base.room_code, base.video_path)
        cfg = get_demo_config(preset, seats_preset=seats, save_evidence=a.evidence, stride=1, **({"pose_imgsz": a.pose_imgsz} if a.pose_imgsz else {}),
                              output_dir=a.out / f"{a.tag}_{preset}")
        t = time.perf_counter()
        run_demo_pipeline(cfg)
        times[preset] = round(time.perf_counter() - t, 1)
        print("RUNTIME", preset, times[preset], flush=True)
    (a.out / f"{a.tag}_runtime.json").write_text(json.dumps(times, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
