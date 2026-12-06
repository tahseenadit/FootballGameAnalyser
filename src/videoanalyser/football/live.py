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
from .config import FootballConfig
from .detector import Detector
from .metrics import PipelineStats, SystemMonitor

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
        # shortest player-to-ball line this frame (rules "nearest"): [track id, metres]
        "nearest": [n[0], round(float(n[1]), 2)] if (n := getattr(analyzer.possession, "nearest", None)) else None,
        # label for that player's box this frame: [track id, "pass" | "interception" | "dribble"]
        "label": list(lb) if (lb := analyzer.possession.frame_label) else None,
        "teams_ready": teams.fitted,
        "events": [e.to_dict() for e in r.events],
        "window": [int(v) for v in window] if window else None,  # zoom region the detector analysed
        "latency_ms": round(latency_ms, 1),
        "dropped": dropped,
        "processed": processed,
    }


def strategy(detector, cfg: FootballConfig) -> dict:
    """Plain-words summary of how players, ball and labels are found (performance panel)."""
    d = detector.describe() if hasattr(detector, "describe") else {"detector": type(detector).__name__}
    return {
        **d,
        "ball_filter": "on the pitch (largest grass area) + grass around it + size vs players",
        "ball_path": f"new ball must be within {cfg.ball_gate_m:g} m of the predicted spot (+{cfg.ball_gate_grow_mps:g} m "
                     f"per second missing); unseen: stand-in keeps moving for up to {cfg.ball_max_gap_s:g} s, "
                     "then whole-frame search",
        "teams": "jersey colour k-means (3 clusters: 2 teams + referees); a team counts after 3 agreeing votes",
        "camera": "pan compensation (phase correlation)" if cfg.compensate_camera else "off",
        "events": "shortest player-to-ball line per frame: same player = dribble, same colour = pass, "
                  "other colour = interception (new player held 2 frames, line <= 3 m, team sure)",
    }


def create_app(detector_factory: Callable[[], Detector], cfg: FootballConfig | None = None,
               metrics_interval_s: float = 1.0, pipeline: bool | None = None):
    """Every ``metrics_interval_s`` the page also gets {"type": "metrics", ...}: CPU / memory / GPU
    sampled on a background thread, pipeline timings, queue sizes, the detection strategy and
    this machine's configuration (0 turns it off).

    ``pipeline``: prepare the next frame (decode, cut the zoom window) while the model works on
    this one. None = on with a GPU, off on CPU, where both stages compete for the same cores
    (measured on a 4-core CPU: 8.5 frames/s without, 6.9 with)."""
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.responses import HTMLResponse

    cfg = cfg or FootballConfig()
    app = FastAPI(title="FootballGameAnalyser live")
    page = resources.files(__package__).joinpath("web/index.html").read_text()
    monitor: list[SystemMonitor] = []  # one sampling thread per server, started with the first viewer

    def get_monitor() -> SystemMonitor | None:
        if not metrics_interval_s:
            return None
        if not monitor:
            try:
                m = SystemMonitor(metrics_interval_s)
                m.start()
                monitor.append(m)
            except Exception as e:  # noqa: BLE001 - e.g. psutil missing: the panel just stays empty
                log.warning("performance monitor unavailable: %r", e)
                return None
        return monitor[0]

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
        send_lock = asyncio.Lock()

        async def send(text: str) -> None:
            async with send_lock:
                await socket.send_text(text)

        # Live (delay 0): keep only the newest frame. Delayed view: the page shows the video
        # `delay` seconds late, so the server can work through a backlog of that length.
        delay = _num(socket.query_params.get("delay"), 0.0)
        fps = _num(socket.query_params.get("fps"), 10.0)
        queue: DropOldestQueue[tuple[bytes, float]] = DropOldestQueue(max(1, int(delay * fps * 0.8)))
        received = 0
        stats = PipelineStats()
        busy = [0]  # frames being decoded / detected / analysed right now
        counts = [0]  # frames analysed and sent
        mon = await asyncio.to_thread(get_monitor)
        plan = strategy(detector, cfg)

        async def report() -> None:
            """Sends the performance numbers; reads snapshots only, never measures on the analysis path."""
            while True:
                await asyncio.sleep(metrics_interval_s)
                if hasattr(detector, "describe"):
                    plan.update(detector.describe())
                await send(json.dumps({
                    "type": "metrics",
                    "system": mon.snapshot() if mon else {},
                    "machine": mon.machine if mon else {},
                    "pipeline": stats.to_dict(),
                    "frames": {"waiting": len(queue), "queue_capacity": queue.maxsize, "in_process": busy[0],
                               "received": received, "processed": stats.processed, "dropped": queue.dropped},
                    "ball_candidates": {"detected": analyzer.ball_candidates[0], "kept": analyzer.ball_candidates[1]},
                    "strategy": plan,
                }, default=_to_builtin))

        # Two stages so the CPU and the model overlap: while the model works on frame N, frame
        # N+1 is decoded and its zoom window cut (from the ball's path one frame older).
        ready: asyncio.Queue = asyncio.Queue(maxsize=1)
        use = pipeline if pipeline is not None else getattr(detector, "device", "cpu") != "cpu"
        prepare = getattr(detector, "prepare", None) if use else None
        decoded = [0]

        async def prepare_stage() -> None:
            while True:
                try:
                    (data, arrived), = await queue.get_upto(1)
                except QueueClosed:
                    await ready.put(None)
                    return
                try:
                    c0 = time.perf_counter()
                    frame = await asyncio.to_thread(decode_message, data, decoded[0])
                    decoded[0] += 1
                    prep = await asyncio.to_thread(prepare, frame) if prepare else frame
                    item = (frame, prep, arrived, (time.perf_counter() - c0) * 1e3)
                except Exception as e:  # a bad frame must not kill the session, and must be visible
                    log.exception("frame failed")
                    await send(json.dumps({"type": "error", "fatal": False, "message": f"{type(e).__name__}: {e}"}))
                    continue
                await ready.put(item)

        async def worker() -> None:
            while True:
                item = await ready.get()
                if item is None:
                    return
                frame, prep, arrived, decode_ms = item
                busy[0] = 1 + ready.qsize()
                try:
                    c1 = time.perf_counter()
                    dets = await asyncio.to_thread(detector.detect_prepared if prepare else detector.detect, prep)
                    c2 = time.perf_counter()
                    r = analyzer.process(frame, dets)
                    feed_back(detector, r)  # the ball's path steers the next zoom windows
                    counts[0] += 1
                    c3 = time.perf_counter()
                    msg = result_message(analyzer, r, (time.monotonic() - arrived) * 1000, queue.dropped,
                                         counts[0], getattr(detector, "last_window", None))
                    text = json.dumps(msg, default=_to_builtin)
                    c4 = time.perf_counter()
                    stats.frame_done({"decode_ms": decode_ms, "detect_ms": (c2 - c1) * 1e3, **analyzer.timings,
                                      "serialize_ms": (c4 - c3) * 1e3, "total_ms": (c4 - c1) * 1e3},
                                     (time.monotonic() - arrived) * 1000)
                except Exception as e:  # a bad frame must not kill the session, and must be visible
                    log.exception("frame failed")
                    await send(json.dumps({"type": "error", "fatal": False, "message": f"{type(e).__name__}: {e}"}))
                    busy[0] = 0
                    continue
                busy[0] = ready.qsize()
                for ev in r.events:
                    log.info("[%7.2fs] %s", ev.t, ev.text)
                await send(text)

        def on_worker_done(t: asyncio.Task) -> None:
            if not t.cancelled() and t.exception() is not None:
                log.error("analysis stopped: %r", t.exception())

        task = asyncio.create_task(worker())
        task.add_done_callback(on_worker_done)
        prep_task = asyncio.create_task(prepare_stage())
        prep_task.add_done_callback(on_worker_done)
        reporter = asyncio.create_task(report()) if metrics_interval_s else None
        try:
            while True:
                data = await socket.receive_bytes()
                received += 1
                await queue.put((data, time.monotonic()))
        except WebSocketDisconnect:
            pass
        finally:
            await queue.close()
            prep_task.cancel()
            task.cancel()
            if reporter is not None:
                reporter.cancel()
            log.info("viewer left: %d frames received, %d dropped", received, queue.dropped)

    return app


def main(argv: list[str] | None = None) -> int:
    from .cli import add_detector_args, detector_from_args

    p = argparse.ArgumentParser(prog="videoanalyser-live", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_detector_args(p)
    p.add_argument("--pipeline", choices=["auto", "on", "off"], default="auto",
                   help="prepare the next frame while the model works on this one (auto: on with a GPU, "
                        "off on CPU, where both compete for the same cores)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    import uvicorn

    app = create_app(lambda: detector_from_args(a), FootballConfig(),
                     pipeline={"auto": None, "on": True, "off": False}[a.pipeline])
    print(f"\n  Open http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port} in Chrome or Edge\n")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
