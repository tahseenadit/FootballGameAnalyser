"""Live browser demo: share a tab or window, get passes / dribbles / interceptions drawn on it.

The browser captures the shared screen (getDisplayMedia), sends JPEG frames over
a WebSocket, and draws the boxes and event labels it gets back. Nothing is
recorded or stored.

Wire format, browser -> server (binary): 8-byte little-endian float64
timestamp in seconds since sharing started, then the JPEG bytes.
Server -> browser (JSON): {"type": "result", "t", "w", "h", "players", "ball",
"holder", "events", "latency_ms", "dropped", "processed"}.

Real time: each connection has a drop-oldest queue of size 1, so if detection
is slower than the frame rate the server always works on the newest frame.
The page also caps frames in flight.
"""


import argparse
import asyncio
import io
import json
import logging
import struct
import time
from importlib import resources
from typing import Callable

from PIL import Image

from ..frame_queue import DropOldestQueue, QueueClosed
from ..frames import Frame
from .analyzer import FootballAnalyzer, feed_back
from .config import EventThresholds, FootballConfig
from .detector import Detector

log = logging.getLogger(__name__)

HEADER = struct.Struct("<d")


def _to_builtin(o):
    """JSON fallback for numpy scalars/arrays from detectors."""
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def _num(v, default: float) -> float:
    try:
        return max(0.0, float(v)) if v is not None else default
    except ValueError:
        return default


def decode_message(data: bytes, index: int) -> Frame:
    if len(data) <= HEADER.size:
        raise ValueError("frame message too short")
    (t,) = HEADER.unpack_from(data)
    img = Image.open(io.BytesIO(data[HEADER.size:]))
    img.load()
    return Frame(index=index, timestamp=float(t), image=img.convert("RGB"))


def result_message(analyzer: FootballAnalyzer, r, latency_ms: float, dropped: int, processed: int,
                   window=None) -> dict:
    teams = analyzer.teams
    return {
        "type": "result",
        "t": r.frame.timestamp,
        "w": r.frame.width,
        "h": r.frame.height,
        "players": [
            {
                "bbox": [round(v, 1) for v in d.bbox],
                "id": d.track_id,
                "team": team,
                "color": "#%02x%02x%02x" % teams.team_color(team),
            }
            for d, team in r.players
        ],
        "ball": [round(v, 1) for v in r.ball.pixel] if r.ball else None,
        "ball_seen": bool(r.ball and r.ball.observed),
        "holder": r.holder_id,
        "teams_ready": teams.fitted,
        "events": [e.to_dict() for e in r.events],
        "window": [int(v) for v in window] if window else None,  # zoom region the detector analysed
        "latency_ms": round(latency_ms, 1),
        "dropped": dropped,
        "processed": processed,
    }


def create_app(detector_factory: Callable[[], Detector], cfg: FootballConfig | None = None):
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse

    cfg = cfg or FootballConfig()
    app = FastAPI(title="FootballGameAnalyser live")
    page = resources.files(__package__).joinpath("web/index.html").read_text()

    @app.get("/")
    async def index() -> HTMLResponse:
        return HTMLResponse(page)

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        try:
            detector = await asyncio.to_thread(detector_factory)  # one tracker state per viewer
        except Exception as e:
            log.error("could not start the detector: %r", e)
            await socket.send_json({"type": "error", "fatal": True, "message": f"Could not start the detector: {e}"})
            await socket.close()
            return
        analyzer = FootballAnalyzer(cfg)
        # Live (delay 0): keep only the newest frame. Delayed view: the page shows the video
        # `delay` seconds late, so the server can work through a backlog of that length.
        delay = _num(socket.query_params.get("delay"), 0.0)
        fps = _num(socket.query_params.get("fps"), 10.0)
        queue: DropOldestQueue[tuple[bytes, float]] = DropOldestQueue(max(1, int(delay * fps * 0.8)))
        received = 0

        async def worker() -> None:
            processed = 0
            while True:
                try:
                    data, arrived = await queue.get()
                except QueueClosed:
                    return
                try:
                    frame = await asyncio.to_thread(decode_message, data, processed)
                    dets = await asyncio.to_thread(detector.detect, frame)
                    r = analyzer.process(frame, dets)
                    feed_back(detector, r)
                    processed += 1
                    msg = result_message(analyzer, r, (time.monotonic() - arrived) * 1000, queue.dropped, processed,
                                         getattr(detector, "last_window", None))
                    text = json.dumps(msg, default=_to_builtin)
                except Exception as e:  # a bad frame must not kill the session, and must be visible
                    log.exception("frame failed")
                    await socket.send_json({"type": "error", "fatal": False, "message": f"{type(e).__name__}: {e}"})
                    continue
                for ev in r.events:
                    log.info("[%7.2fs] %s", ev.t, ev.text)
                await socket.send_text(text)

        def on_worker_done(t: asyncio.Task) -> None:
            if not t.cancelled() and t.exception() is not None:
                log.error("analysis stopped: %r", t.exception())

        task = asyncio.create_task(worker())
        task.add_done_callback(on_worker_done)
        try:
            while True:
                data = await socket.receive_bytes()
                received += 1
                await queue.put((data, time.monotonic()))
        except WebSocketDisconnect:
            pass
        finally:
            await queue.close()
            task.cancel()
            log.info("viewer left: %d frames received, %d dropped", received, queue.dropped)

    return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="videoanalyser-live", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="yolo11n.pt", help="YOLO weights; use a GPU for bigger models")
    p.add_argument("--imgsz", type=int, default=1280, help="detector input size; the ball needs >= 1280")
    p.add_argument("--rules", choices=["quick", "possession"], default="quick", help="quick: decide from a few frames (default)")
    p.add_argument("--search", choices=["window", "focus", "full"], default="window",
                   help="window: zoom on the ball (fastest, default); focus: whole frame at 640 + ball window; full: whole frame at --imgsz")
    p.add_argument("--ball-conf", type=float, default=0.05, help="min confidence for ball detections")
    p.add_argument("--device", default="auto", help="auto (default), cpu, mps (Apple Silicon) or a CUDA id like 0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    for f, v in vars(EventThresholds()).items():
        p.add_argument("--" + f.replace("_", "-"), type=float, default=v)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    import uvicorn

    from .detector import UltralyticsDetector

    th = EventThresholds(**{f: getattr(a, f) for f in vars(EventThresholds())})
    app = create_app(lambda: UltralyticsDetector(a.weights, imgsz=a.imgsz, ball_conf=a.ball_conf, device=a.device,
                                              search=a.search),
                     FootballConfig(thresholds=th, rules=a.rules))
    print(f"\n  Open http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port} in Chrome or Edge\n")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
