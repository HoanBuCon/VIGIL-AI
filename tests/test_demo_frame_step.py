"""frame_step: the per-frame steps shared by the CLI runner and the web DemoRuntime."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from classroom_monitor.demo import frame_step


class _Pipeline:
    def __init__(self):
        self.calls = []

    def process_frame(self, frame, idx, ts):
        self.calls.append((idx, ts))
        return "RESULT"


class _Pacer:
    def __init__(self):
        self.seen = []

    def analysed_frame(self, ts):
        self.seen.append(ts)


class _Buffer:
    def __init__(self):
        self.triggers = []

    def trigger_clip(self, **kw):
        self.triggers.append(kw)
        return SimpleNamespace(output_path=Path("clip.mp4"))


def _event(frame=None):
    return SimpleNamespace(event_id="EV1", track_id=7, behavior="HEAD TURN", evidence_path=None, evidence_frame=frame)


def _call(tmp_path, event, **kw):
    events, buf = [], _Buffer()
    base = dict(all_events=events, evidence_buffer=buf, evidence_dir=tmp_path,
                frame=np.zeros((4, 4, 3), np.uint8), frame_idx=12, timestamp_ms=366.0, save_evidence=True)
    base.update(kw)
    return events, buf, frame_step.record_incident(event, **base)


def test_analyse_frame_runs_pipeline_then_pacer():
    pipe, pacer = _Pipeline(), _Pacer()
    assert frame_step.analyse_frame(pipe, pacer, object(), 3, 66.0) == "RESULT"
    assert pipe.calls == [(3, 66.0)] and pacer.seen == [66.0]


def test_record_incident_triggers_clip_and_writes_snapshot(tmp_path):
    ev = _event()
    events, buf, job = _call(tmp_path, ev)
    assert events == [ev] and job.output_path == Path("clip.mp4")
    assert buf.triggers == [dict(event_id="EV1", track_id=7, behavior="HEAD TURN", frame_idx=12, timestamp_ms=366.0)]
    assert ev.evidence_path == str(tmp_path / "EV1_snapshot.jpg") and (tmp_path / "EV1_snapshot.jpg").is_file()


def test_record_incident_without_evidence_only_collects(tmp_path):
    ev = _event()
    events, buf, job = _call(tmp_path, ev, save_evidence=False)
    assert events == [ev] and job is None and buf.triggers == [] and ev.evidence_path is None
    assert not list(tmp_path.iterdir())


def test_record_incident_event_frame_and_write_check(tmp_path):
    ev = _event(frame=np.full((2, 2, 3), 255, np.uint8))
    _call(tmp_path, ev, prefer_event_frame=True, require_written=True)
    assert cv2.imread(str(tmp_path / "EV1_snapshot.jpg")).shape[:2] == (2, 2)
    bad = _event(frame=np.zeros((0, 0, 3), np.uint8))  # cv2.imwrite fails on an empty image
    try:
        _call(tmp_path, bad, prefer_event_frame=True, require_written=True)
    except cv2.error:
        return  # some OpenCV builds raise instead of returning False: nothing was recorded either way
    assert bad.evidence_path is None
