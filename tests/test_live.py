import io
import struct

import pytest
from PIL import Image

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from football_sim import FPS, SimDetector, frame_at  # noqa: E402
from videoanalyser.football.config import FootballConfig  # noqa: E402
from videoanalyser.football.live import create_app, decode_message  # noqa: E402


def recv(ws):
    """Next message, skipping the once-a-second performance reports."""
    while True:
        r = ws.receive_json()
        if r.get("type") != "metrics":
            return r


def message(t: float) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(frame_at(t)[0]).save(buf, "JPEG", quality=90)
    return struct.pack("<d", t) + buf.getvalue()


def test_page_is_served():
    client = TestClient(create_app(SimDetector))
    r = client.get("/")
    assert r.status_code == 200 and "getDisplayMedia" in r.text and "/ws" in r.text


def test_decode_message():
    f = decode_message(message(1.5), 7)
    assert f.timestamp == 1.5 and f.index == 7 and f.image.size == (1280, 720)


def test_websocket_streams_boxes_and_events():
    app = create_app(SimDetector, FootballConfig(team_warmup_samples=40))
    events, results = [], []
    with TestClient(app).websocket_connect("/ws") as ws:
        for i in range(8 * FPS):
            ws.send_bytes(message(i / FPS))
            r = recv(ws)  # lock-step: no frame is dropped
            results.append(r)
            events += r["events"]
    assert [(e["kind"], e["from_id"], e["to_id"]) for e in events] == [
        ("dribble", 1, 1), ("pass", 1, 2), ("interception", 2, 5)]
    last = results[-1]
    assert last["teams_ready"] and last["holder"] == 5 and last["dropped"] == 0
    assert len(last["players"]) == 9 and last["ball"] is not None and (last["w"], last["h"]) == (1280, 720)
    assert {p["team"] for p in last["players"]} == {"A", "B", None}


def test_bad_frame_reports_error_and_session_continues():
    with TestClient(create_app(SimDetector)).websocket_connect("/ws") as ws:
        ws.send_bytes(struct.pack("<d", 0.0) + b"not a jpeg")
        assert recv(ws)["type"] == "error"
        ws.send_bytes(message(0.1))
        assert recv(ws)["type"] == "result"


def test_detector_start_failure_is_reported_to_the_page():
    def broken():
        raise ValueError("Invalid CUDA 'device=0' requested")

    with TestClient(create_app(broken)).websocket_connect("/ws") as ws:
        r = recv(ws)
    assert r["type"] == "error" and r["fatal"] and "CUDA" in r["message"]


def test_numpy_typed_detections_are_sent():
    """Real trackers return numpy float32 boxes; they must still reach the page (regression)."""
    import numpy as np

    from videoanalyser.football.types import Detection

    class NumpyDetector(SimDetector):
        def detect(self, frame):
            return [Detection(d.cls, tuple(np.float32(v) for v in d.bbox), np.float32(d.conf),
                              None if d.track_id is None else np.int64(d.track_id))
                    for d in super().detect(frame)]

    with TestClient(create_app(NumpyDetector, FootballConfig(team_warmup_samples=40))).websocket_connect("/ws") as ws:
        for i in range(10):
            ws.send_bytes(message(i / FPS))
            r = recv(ws)
            assert r["type"] == "result", r
    assert len(r["players"]) == 9 and r["ball"] is not None


def test_results_carry_shortest_line_and_box_label():
    """The page needs these to draw the thick shortest line and the per-frame box label (regression)."""
    labels = []
    with TestClient(create_app(SimDetector, FootballConfig(team_warmup_samples=40))).websocket_connect("/ws") as ws:
        for i in range(6 * FPS):
            ws.send_bytes(message(i / FPS))
            r = recv(ws)
            labels.append(r["label"])
    assert r["nearest"] is not None and len(r["nearest"]) == 2
    kinds = {lb[1] for lb in labels if lb}
    assert {"dribble", "pass"} <= kinds


def test_performance_metrics_are_reported():
    import time as _t

    app = create_app(SimDetector, FootballConfig(team_warmup_samples=40), metrics_interval_s=0.2)
    with TestClient(app).websocket_connect("/ws") as ws:
        for i in range(10):
            ws.send_bytes(message(i / FPS))
            recv(ws)
        _t.sleep(0.5)
        ws.send_bytes(message(1.0))
        m = None
        for _ in range(10):
            r = ws.receive_json()
            if r["type"] == "metrics" and r["system"]:
                m = r
                break
    assert m is not None
    assert m["system"]["cpu_process"]["last"] is not None and m["system"]["mem_process_mb"]["max"] > 0
    assert m["machine"]["cores"] and m["machine"]["ram_gb"] > 0
    st = m["pipeline"]["stages"]
    assert st["detect_ms"]["max"] is not None and st["total_ms"]["avg"] > 0 and st["ball_ms"]["last"] is not None
    assert m["pipeline"]["latency_ms"]["max"] is not None and m["pipeline"]["throughput_fps"]["max"] > 0
    assert m["frames"]["processed"] >= 10 and m["frames"]["queue_capacity"] >= 1
    assert "events" in m["strategy"] and "ball_filter" in m["strategy"]


def test_stat_tracks_last_avg_max():
    from videoanalyser.football.metrics import Stat

    s = Stat(smoothing=0.5)
    for v in (10, 30, 20):
        s.add(v)
    assert s.to_dict() == {"last": 20, "avg": 20.0, "max": 30}


def test_waiting_frames_are_detected_in_batches_and_answered_in_order():
    import time as _t

    sizes = []

    class SlowBatchDetector(SimDetector):
        def detect(self, frame):
            _t.sleep(0.05)
            return super().detect(frame)

        def detect_batch(self, frames):
            sizes.append(len(frames))
            _t.sleep(0.05)
            return [SimDetector.detect(self, f) for f in frames]

    app = create_app(SlowBatchDetector, FootballConfig(team_warmup_samples=40), metrics_interval_s=0, batch_size=4)
    with TestClient(app).websocket_connect("/ws?delay=6&fps=10") as ws:
        for i in range(12):
            ws.send_bytes(message(i / FPS))
        ts = [recv(ws)["t"] for _ in range(12)]
    assert ts == sorted(ts) and len(ts) == 12
    assert max(sizes) > 1 and max(sizes) <= 4


def test_queue_get_upto_takes_what_is_waiting():
    import asyncio

    from videoanalyser.frame_queue import DropOldestQueue

    async def go():
        q = DropOldestQueue(10)
        for i in range(3):
            await q.put(i)
        return await q.get_upto(5)

    assert asyncio.run(go()) == [0, 1, 2]  # does not wait for 5


def test_keyframe_mode_detects_every_third_frame_and_labels_every_frame():
    """Delayed view: detector on frames 0, 3, 6 ...; the frames between are filled in and still
    get a result, in order, with the same events as detecting every frame."""
    calls = []

    class Counting(SimDetector):
        def detect(self, frame):
            calls.append(frame.index)
            return super().detect(frame)

    app = create_app(Counting, FootballConfig(team_warmup_samples=40), keyframe_every=3)
    n = 8 * FPS
    events, results = [], []
    with TestClient(app).websocket_connect("/ws?delay=12&fps=10") as ws:
        for i in range(n):
            ws.send_bytes(message(i / FPS))
        expected = (n - 1) // 3 * 3 + 1  # frames after the last keyframe wait for the next one
        while len(results) < expected:
            r = recv(ws)
            assert r["type"] == "result", r
            results.append(r)
            events += r["events"]
    assert calls == list(range(0, n, 3))
    assert [r["t"] for r in results] == [i / FPS for i in range(expected)]
    assert all(len(r["players"]) == 9 for r in results[1:])
    assert [(e["kind"], e["from_id"], e["to_id"]) for e in events] == [
        ("dribble", 1, 1), ("pass", 1, 2), ("interception", 2, 5)]
