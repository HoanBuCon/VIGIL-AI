"""Build a clean demo database for VIGIL (Classroom + One), separate from the working one.

It contains only:
  - the three demo videos as rooms CLASSROOM-01/02/03, with the Seat ROIs copied from the
    working database (room 03 takes the ROI v2 layout, CLASSROOM-03-V2, its best result);
  - one account: admin (role ADMIN);
  - one VIGIL One exam, join code DTC, with one candidate;
  - the recorded VIGIL One sessions bundled in demo_video/one/ (video, incidents, clips), each
    copied to its own new session, so the demo database never shares files with the working one.

    venv\\Scripts\\python.exe scripts\\seed_demo.py --export-one <session id>=one-01
        (once) bundle a VIGIL One session of the working database into demo_video/one/one-01/

    venv\\Scripts\\python.exe scripts\\seed_demo.py            build data\\vigil_demo.db
    venv\\Scripts\\python.exe scripts\\seed_demo.py --fresh    rebuild it (the old file is kept as a backup)
    start_vigil.bat --demo   /   VIGIL_DEMO.bat                 run the system on it

The demo password and PIN below are for a demo on your own machine; pass --password / --pin
to choose others.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PASSWORD = "vigil-demo-2026"
DEFAULT_PIN = "2026"
ADMIN = ("admin", "Quản trị hệ thống", "ADMIN")
EXAM_NAME = "Kỳ thi cuối học kỳ"
JOIN_CODE = "DTC"
CANDIDATE = ("DTC235200296", "Trần Trọng Hoàn")
# demo room -> room in the working database whose Seat ROIs it gets
SEAT_SOURCES = {"CLASSROOM-01": "CLASSROOM-01", "CLASSROOM-02": "CLASSROOM-02", "CLASSROOM-03": "CLASSROOM-03-V2"}
ONE_BUNDLES = ROOT / "demo_video" / "one"  # recorded VIGIL One sessions, like the Classroom demo videos
BUNDLE_FILE = "session.json"


def _rows(con: sqlite3.Connection, sql: str, params: tuple) -> list[dict]:
    con.row_factory = sqlite3.Row
    return [dict(r) for r in con.execute(sql, params)]


def _rel(path: str | None, folder: Path) -> str | None:
    """A stored absolute path as a path inside the session folder (None when it is elsewhere)."""
    if not path:
        return None
    try:
        return Path(path).resolve().relative_to(folder.resolve()).as_posix()
    except ValueError:
        return None


def export_one_session(source_db: Path, session_id: str, label: str) -> Path:
    """Bundle a VIGIL One session (rows + evidence folder) into demo_video/one/<label>/."""
    con = sqlite3.connect(f"file:{source_db.as_posix()}?mode=ro", uri=True)
    try:
        session = _rows(con, "SELECT * FROM exam_sessions WHERE id = ? AND product = 'ONE'", (session_id,))
        if not session:
            raise SystemExit(f"No VIGIL One session {session_id} in {source_db}")
        events = _rows(con, "SELECT * FROM detection_events WHERE session_id = ?", (session_id,))
        evidence = _rows(con, "SELECT f.* FROM evidence_files f JOIN detection_events e ON e.id = f.event_id "
                              "WHERE e.session_id = ?", (session_id,))
        segments = _rows(con, "SELECT * FROM session_video_segments WHERE session_id = ? ORDER BY seq", (session_id,))
    finally:
        con.close()
    src = Path(os.getenv("VIGIL_ONE_EVIDENCE_ROOT", ROOT / "data" / "one_evidence")).resolve() / session_id
    out = ONE_BUNDLES / label
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    for row in [*session, *segments]:
        for key in ("video_path", "file_path"):
            if key in row:
                row[key] = _rel(row[key], src)
    for row in evidence:
        for key in ("file_path", "snapshot_path", "video_path"):
            row[key] = _rel(row[key], src)
    (out / BUNDLE_FILE).write_text(json.dumps(
        {"session": session[0], "events": events, "evidence": evidence, "segments": segments},
        ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return out


def import_one_bundles(db_path: Path, evidence_root: Path, *, exam_id: str, candidate_id: str,
                       candidate_code: str, one_room_id: str) -> list[str]:
    """Copy every bundle of demo_video/one/ into the demo database as a new session; returns their labels."""
    if not ONE_BUNDLES.is_dir():
        return []
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys=ON")
    done = []
    try:
        for bundle in sorted(p for p in ONE_BUNDLES.iterdir() if (p / BUNDLE_FILE).is_file()):
            data = json.loads((bundle / BUNDLE_FILE).read_text(encoding="utf-8"))
            sid = str(uuid.uuid4())
            dest = evidence_root / sid
            shutil.copytree(bundle, dest, ignore=shutil.ignore_patterns(BUNDLE_FILE))

            def place(rel):
                return str(dest / rel) if rel else None

            session = dict(data["session"])
            is_candidate = session.get("subject_ref") == candidate_code
            session.update(id=sid, room_id=one_room_id, camera_id=None, proctor_user_id=None, device_id=None,
                           closed_by=None, exam_id=exam_id if is_candidate else None,
                           candidate_id=candidate_id if is_candidate else None,
                           video_path=place(session.get("video_path")))
            _insert(con, "exam_sessions", session)
            event_ids = {}
            for event in data["events"]:
                event = dict(event)
                event_ids[event["id"]] = new_id = str(uuid.uuid4())
                event.update(id=new_id, session_id=sid, room_id=one_room_id, camera_id=None, seat_id=None,
                             review_status="PENDING", reviewer_note=None)
                _insert(con, "detection_events", event)
            for ev in data["evidence"]:
                ev = dict(ev)
                ev.update(id=str(uuid.uuid4()), event_id=event_ids[ev["event_id"]], file_path=place(ev["file_path"]),
                          snapshot_path=place(ev["snapshot_path"]), video_path=place(ev["video_path"]))
                _insert(con, "evidence_files", ev)
            for seg in data["segments"]:
                seg = dict(seg)
                seg.update(id=str(uuid.uuid4()), session_id=sid, file_path=place(seg["file_path"]))
                _insert(con, "session_video_segments", seg)
            done.append(f"{bundle.name} ({session.get('subject_ref')}, {len(data['events'])} incidents)")
        con.commit()
    finally:
        con.close()
    return done


def _insert(con: sqlite3.Connection, table: str, row: dict) -> None:
    cols = [r[1] for r in con.execute(f"PRAGMA table_info({table})")]
    keys = [k for k in row if k in cols]
    con.execute(f"INSERT INTO {table} ({', '.join(keys)}) VALUES ({', '.join('?' * len(keys))})",
                [row[k] for k in keys])


def read_seats(source_db: Path) -> dict[str, list[dict]]:
    """Seat rows per demo room code, read (read-only) from the working database."""
    con = sqlite3.connect(f"file:{source_db.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        out = {}
        for demo_room, src_room in SEAT_SOURCES.items():
            rows = con.execute(
                "SELECT s.seat_code, s.seat_label, s.polygon_json, s.enabled, s.context_json FROM seats s "
                "JOIN exam_rooms r ON r.id = s.room_id WHERE r.room_code = ? ORDER BY s.seat_code", (src_room,)
            ).fetchall()
            out[demo_room] = [dict(r) for r in rows]
        return out
    finally:
        con.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database", default="data/vigil_demo.db", help="SQLite file to build")
    parser.add_argument("--seats-from", default="data/vigil_proctoring.db", help="Working database with the Seat ROIs")
    parser.add_argument("--fresh", action="store_true", help="Rebuild: move an existing file aside as a backup first")
    parser.add_argument("--password", default=DEFAULT_PASSWORD, help="Password of the admin account")
    parser.add_argument("--pin", default=DEFAULT_PIN, help="PIN of the VIGIL One candidate")
    parser.add_argument("--no-pairing-code", action="store_true", help="Accepted for compatibility (no pairing code is printed)")
    parser.add_argument("--export-one", metavar="SESSION_ID=LABEL", action="append", default=[],
                        help="Bundle a VIGIL One session of --seats-from into demo_video/one/LABEL/ and stop")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Vietnamese names on a cp1252 console
    if args.export_one:
        source = Path(args.seats_from) if Path(args.seats_from).is_absolute() else ROOT / args.seats_from
        for item in args.export_one:
            session_id, _, label = item.partition("=")
            print("Bundled", export_one_session(source, session_id.strip(), label.strip() or session_id[:8]))
        return 0

    db_path = Path(args.database)
    db_path = db_path if db_path.is_absolute() else ROOT / db_path
    seats_from = Path(args.seats_from)
    seats_from = seats_from if seats_from.is_absolute() else ROOT / seats_from
    if db_path.resolve() == seats_from.resolve():
        parser.error("--database must not be the working database")
    if db_path.exists():
        if not args.fresh:
            print(f"{db_path} already exists; use --fresh to rebuild it.")
            return 0
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for suffix in ("", "-wal", "-shm"):
            old = Path(str(db_path) + suffix)
            if old.exists():
                old.rename(old.with_name(f"{db_path.stem}.backup-{stamp}{db_path.suffix}{suffix}"))
        print(f"Old demo database kept as {db_path.stem}.backup-{stamp}{db_path.suffix}")

    seats = read_seats(seats_from) if seats_from.exists() else {}
    db_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"  # read by storage.database on import
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    from server import ensure_calibration_sources
    from storage.auth_service import create_user
    from storage.database import SessionLocal, init_db
    from storage.db_models import Camera, Candidate, Exam, ExamRoom, ExamSite, SeatROI
    from storage.one_service import ensure_one_room, one_evidence_root
    from storage.online_exam_service import import_candidates, set_join_code

    init_db()
    db = SessionLocal()
    try:
        db.add(ExamSite(name="VIGIL Demo"))  # a site exists, so the Hub adds no sample rooms
        db.commit()
        ensure_calibration_sources(db)  # rooms + video cameras of the three demo videos
        ensure_one_room(db)
        for code, rows in seats.items():
            room = db.query(ExamRoom).filter(ExamRoom.room_code == code).one()
            camera = db.query(Camera).filter(Camera.room_id == room.id).first()
            room.capacity = len(rows) or room.capacity
            for row in rows:
                seat_code = row["seat_code"].replace("CLASSROOM-03-V2", "CLASSROOM-03")
                db.add(SeatROI(room_id=room.id, camera_id=camera.id if camera else None, seat_code=seat_code,
                            seat_label=row["seat_label"], polygon_json=row["polygon_json"],
                            enabled=bool(row["enabled"]),
                            context_json=row["context_json"]))
        db.commit()
        if db.query(Exam).count() == 0:
            create_user(db, *ADMIN, args.password)
            exam = Exam(name=EXAM_NAME, status="ACTIVE", join_open=True, created_by="seed_demo")
            db.add(exam)
            db.commit()
            set_join_code(db, exam, JOIN_CODE)
            import_candidates(db, exam, [{"candidate_code": CANDIDATE[0], "full_name": CANDIDATE[1], "pin": args.pin}])
            candidate = db.query(Candidate).filter(Candidate.exam_id == exam.id).one()
            bundles = import_one_bundles(db_path, one_evidence_root(), exam_id=exam.id, candidate_id=candidate.id,
                                         candidate_code=CANDIDATE[0], one_room_id=ensure_one_room(db).id)
        else:
            bundles = []

        print(f"Demo database : {db_path}")
        for code in SEAT_SOURCES:
            print(f"  {code}: {len(seats.get(code, []))} seats (from {SEAT_SOURCES[code]})")
        print(f"  Account     : {ADMIN[0]} (password: --password, default in scripts/seed_demo.py)")
        print(f"  VIGIL One   : join code {JOIN_CODE}, candidate {CANDIDATE[0]} (PIN: --pin, default in scripts/seed_demo.py)")
        for label in bundles:
            print(f"  One session : {label}")
        print("Start         : VIGIL_DEMO.bat   (or start_vigil.bat --demo)")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
