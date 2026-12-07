"""Run the demo pipeline on the frames a past LIVE run analysed (scratch DB), to reproduce live-path results headlessly.

    venv/Scripts/python.exe scripts/run_demo_live_sim.py --tag livesim            # schedule from the newest live run of each room
    venv/Scripts/python.exe scripts/eval_demo_gt.py --prefix livesim_ --verbose

A LIVE run analyses only the frames the machine keeps up with (``RealtimePacer``): irregular gaps of 33 ms to 1 s.
``frames.jsonl`` of a live run (``data/demo_runs/DEMO-*-<room>/``) holds the analysed timestamps; every other frame
is passed over here by making ``SRSv2Pipeline.process_frame`` return an empty result.  Seats come read-only from
data/vigil_proctoring.db; the real DB is never written.
"""
from __future__ import annotations
import argparse, json, os, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = f"sqlite:///{(Path(tempfile.gettempdir()) / 'vigil-gt-scratch.db').as_posix()}"


def schedule_for(room: str, runs: Path, fps: float = 30.0):
    """Frame indices (1-based, as the pipeline counts) analysed by the newest live run of ``room``."""
    dirs = sorted(runs.glob(f"DEMO-*-{room}"), key=lambda p: p.stat().st_mtime)
    for d in reversed(dirs):
        f = d / "frames.jsonl"
        if f.exists():
            return {int(round(json.loads(l)["t"] * fps / 1000.0)) + 1 for l in f.open()}, d.name
    raise SystemExit(f"no live run with frames.jsonl for {room}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", default=["classroom-01", "classroom-02", "classroom-03"])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "behavior" / "gt")
    ap.add_argument("--tag", default="livesim")
    ap.add_argument("--runs", type=Path, default=ROOT / "data" / "demo_runs")
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "vigil_proctoring.db")
    ap.add_argument("--seats-room", default=None, help="take the Seat ROIs of this room code (a copy of the video's room, same seat codes) instead of the video's own room")
    ap.add_argument("--pose-imgsz", type=int, default=None, help="override the pose input size (default: the preset's)")
    a = ap.parse_args()
    from classroom_monitor.behavior_model.seat_sequences import load_room_seats
    from classroom_monitor.demo.config import get_demo_config
    from classroom_monitor.demo.runner import run_demo_pipeline
    from classroom_monitor.pipeline import srs_v2_pipeline as pl

    original = pl.SRSv2Pipeline.process_frame
    for preset in a.videos:
        keep, source = schedule_for(preset, a.runs)
        print("SCHEDULE", preset, len(keep), "frames from", source, flush=True)

        def process_frame(self, frame, frame_idx, timestamp_ms, _keep=keep):
            if frame_idx not in _keep:
                return pl.SRSv2FrameResult(timings_ms={k: 0.0 for k in ("perception", "head_observation", "temporal", "patterns", "risk")})
            return original(self, frame, frame_idx, timestamp_ms)

        pl.SRSv2Pipeline.process_frame = process_frame
        base = get_demo_config(preset)
        seats = load_room_seats(a.db, a.seats_room or base.room_code, base.video_path)
        cfg = get_demo_config(preset, seats_preset=seats, save_evidence=False, stride=1, **({"pose_imgsz": a.pose_imgsz} if a.pose_imgsz else {}), output_dir=a.out / f"{a.tag}_{preset}")
        run_demo_pipeline(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
