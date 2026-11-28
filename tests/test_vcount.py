"""Unit, mocked-RTSP, and crash-recovery tests for the visitor counter pipeline."""
import json
import sqlite3
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from vcount.align import ARCFACE_DST, align_face, face_quality, frontalness, pre_quality, sharpness
from vcount.detector import Detection
from vcount.pipeline import Pipeline, run
from vcount.recognition import Gallery
from vcount.source import LiveSource
from vcount.store import Store
from vcount.tracker import Tracker
from vcount.visits import Event, Visits


def _det(x1, y1, x2, y2, score=0.9):
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    w, h = x2 - x1, y2 - y1
    kps = np.array(
        [
            [x1 + 0.3 * w, y1 + 0.35 * h],
            [x1 + 0.7 * w, y1 + 0.35 * h],
            [cx, y1 + 0.55 * h],
            [x1 + 0.35 * w, y1 + 0.75 * h],
            [x1 + 0.65 * w, y1 + 0.75 * h],
        ],
        dtype=np.float32,
    )
    return Detection(np.array([x1, y1, x2, y2], dtype=np.float32), score, kps)


def test_gallery_caps_embeddings_and_keeps_registration():
    g = Gallery(threshold=0.4, max_per_id=4)
    embs = []
    for i in range(10):
        v = np.zeros(512, dtype=np.float32)
        v[i] = 1.0
        embs.append(v)
        g.add(1, v)

    assert len(g.embs[1]) == 4
    # Index 0 (registration embedding) must be preserved
    assert np.allclose(g.embs[1][0], embs[0])
    assert g.similarity(1, embs[0]) > 0.99
    assert g.match(embs[9]) == (1, 1.0)
    # Oldest non-registration embeddings dropped
    assert g.similarity(1, embs[1]) == 0.0


def test_pre_quality_is_exact_upper_bound():
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    for d in [_det(40, 40, 140, 140, 0.9), _det(40, 40, 60, 60, 0.9), _det(40, 40, 140, 140, 0.3)]:
        aligned = align_face(frame, d)
        pq = pre_quality(d)
        fq = face_quality(d, aligned)
        assert abs(fq - min(pq, sharpness(aligned))) < 1e-9
        assert pq >= fq - 1e-9
        assert 0.0 <= frontalness(d.kps) <= 1.0


def test_tracker_associates_and_expires():
    tr = Tracker(max_age_s=1.0, iou_threshold=0.3)
    d1 = _det(10, 10, 60, 60)
    matched, new, removed = tr.update([d1], 0.0)
    assert len(matched) == 0 and len(new) == 1 and len(removed) == 0
    tid = new[0].track_id

    d2 = _det(14, 14, 64, 64)
    matched, new, removed = tr.update([d2], 0.5)
    assert [t.track_id for t in matched] == [tid]
    assert not new and not removed

    matched, new, removed = tr.update([], 2.0)
    assert [t.track_id for t in removed] == [tid]
    assert tr.tracks == []


def test_visits_entry_exit_lifecycle():
    v = Visits(exit_grace_s=2.0)
    bbox = np.array([10, 10, 50, 50], dtype=np.float32)
    crop = np.zeros((40, 40, 3), dtype=np.uint8)
    ev1 = v.seen(1, 1.0, bbox, crop, 0.5, bbox, crop)
    assert ev1 is not None and ev1.event == "entry" and ev1.video_time_s == 0.5
    assert v.seen(1, 2.0, bbox, crop, 0.5, bbox, crop) is None
    assert v.expire(3.5) == []
    exits = v.expire(4.1)
    assert len(exits) == 1 and exits[0].event == "exit" and exits[0].video_time_s == 2.0


def test_store_crash_reconciliation(tmp_path):
    store = Store(tmp_path)
    fid = store.add_face(np.ones(512, dtype=np.float32) / np.sqrt(512), 1.0)
    crop = np.full((32, 32, 3), 128, dtype=np.uint8)
    ev = Event(fid, "entry", 1.25, np.array([10, 20, 42, 52], dtype=np.float32), crop)
    store.add_event(ev)
    # Simulate a crash right after db.commit() before flush() wrote events.jsonl:
    # crop must already exist on disk and decode!
    crop_rel = store.db.execute("SELECT crop FROM events").fetchone()[0]
    assert cv2.imread(str(tmp_path / crop_rel)) is not None
    store.pending_lines.clear()
    store.close()

    # Write a torn last line into events.jsonl
    jsonl_path = tmp_path / "events.jsonl"
    jsonl_path.write_text('{"face_id": 999', encoding="utf-8")

    # Reopen Store -> must drop torn line and recover committed DB row into events.jsonl
    store2 = Store(tmp_path)
    store2.close()
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["face_id"] == fid and rec["event"] == "entry" and rec["video_time_s"] == 1.25
    assert rec["crop"] == crop_rel


class _FakeCapture:
    def __init__(self, frames_with_pts):
        self._items = list(frames_with_pts)
        self._idx = 0
        self._pts_ms = 0.0
        self.released = False

    def read(self):
        if self._idx >= len(self._items):
            return False, None
        frame, pts_ms = self._items[self._idx]
        self._idx += 1
        self._pts_ms = pts_ms
        return True, frame

    def get(self, prop):
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self._pts_ms
        return 0.0

    def release(self):
        self.released = True


def test_live_source_reconnect_and_cleanup():
    f = np.zeros((64, 64, 3), dtype=np.uint8)
    caps = []
    attempt = 0

    def open_cap(url):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            c = _FakeCapture([(f.copy(), 100.0), (f.copy(), 140.0)])
        elif attempt == 2:
            c = _FakeCapture([])  # failed/empty reconnect attempt
        else:
            c = _FakeCapture([(f.copy(), 0.0), (f.copy(), 40.0)])
        caps.append(c)
        return c

    src = LiveSource("rtsp://mock/stream", open_capture=open_cap, reconnect_s=0.05)
    got_times = []
    deadline = time.monotonic() + 3.0
    while len(got_times) < 3 and time.monotonic() < deadline:
        item = src.read(timeout=0.2)
        if item is not None:
            frame, t_s, _ = item
            assert frame.shape == (64, 64, 3)
            got_times.append(t_s)
    src.close()

    assert not src.ended
    assert not src._thread.is_alive()
    assert attempt >= 2
    assert all(c.released for c in caps)
    assert got_times == sorted(got_times) and len(got_times) >= 2


def test_live_source_pipeline_survives_drop_and_stops_cleanly(tmp_path):
    f = np.zeros((120, 160, 3), dtype=np.uint8)
    attempt = 0

    def open_cap(url):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            return _FakeCapture([(f.copy(), 0.0), (f.copy(), 40.0)])
        if attempt == 2:
            time.sleep(0.15)  # simulate transient stream drop while pipeline waits
            return _FakeCapture([(f.copy(), 0.0), (f.copy(), 40.0)])
        time.sleep(0.05)
        return _FakeCapture([(f.copy(), 80.0)])

    class _DummyDet:
        def __init__(self):
            self.seen_shapes = []

        def detect_mirrored(self, frame, allow_mirror=True):
            self.seen_shapes.append(frame.shape)
            return []

    class _DummyEmb:
        pass

    cfg = {
        "detection_frame_skip": 1,
        "min_face_px": 32,
        "registration_min_quality": 0.5,
        "match_threshold": 0.4,
        "track_max_age_s": 1.0,
        "exit_grace_s": 2.0,
    }
    store = Store(tmp_path)
    det = _DummyDet()
    pipeline = Pipeline(cfg, det, _DummyEmb(), store)
    src = LiveSource("rtsp://mock/live", open_capture=open_cap, reconnect_s=0.05)
    stop = threading.Event()

    def stopper():
        time.sleep(0.45)
        stop.set()

    t = threading.Thread(target=stopper, daemon=True)
    t.start()
    metrics = run(pipeline, src, stop)
    src.close()
    store.close()
    t.join(timeout=1.0)

    assert metrics["frames_processed"] >= 2
    assert all(s == (120, 160, 3) for s in det.seen_shapes)
    assert not src._thread.is_alive()
