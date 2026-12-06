"""Live browser demo: share a tab or window, get passes / dribbles / interceptions drawn on it.

The browser captures the shared screen (getDisplayMedia), sends JPEG frames over
a WebSocket, and draws the boxes and event labels it gets back. Nothing is
recorded or stored.

Wire format, browser -> server (binary): 8-byte little-endian float64
timestamp in seconds since sharing started, then the JPEG bytes.
Server -> browser (JSON): {"type": "result", "t", "w", "h", "players", "ball",
"holder", "events", "latency_ms", "dropped", "processed"}.

With ``--rules llm`` the server also sends {"type": "events", "events", "llm_ms",
"window": [t0, t1]} whenever the LLM has judged a batch of frames.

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
from .keyframes import KeyframeFiller, merge_ball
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
        # label for that player's box this frame: [track id, "pass" | "interception" | "dribble"].
        # Only sent by rules with per-frame labels; others label boxes from events.
        **({"label": list(lb) if (lb := analyzer.possession.frame_label) else None}
           if hasattr(analyzer.possession, "frame_label") else {}),
        "teams_ready": teams.fitted,
        "events": [e.to_dict() for e in r.events],
        "window": [int(v) for v in window] if window else None,  # zoom region the detector analysed
        "latency_ms": round(latency_ms, 1),
        "dropped": dropped,
        "processed": processed,
    }


def strategy(detector, cfg: FootballConfig) -> dict:
    """Plain-words summary of how players, ball and events are found (performance panel)."""
    d = detector.describe() if hasattr(detector, "describe") else {"detector": type(detector).__name__}
    rules = {
        "nearest": "shortest player-to-ball line per frame: same player = dribble, same colour = pass, "
                   "other colour = interception (new player held 2 frames, line <= 3 m, team sure)",
        "quick": "owner within 2 m confirmed 2 frames; dribble = ball and owner move together; owner change = pass/interception",
        "possession": "possession state machine (slower, stricter)",
        "llm": "an LLM judges batches of positions",
    }.get(cfg.rules, cfg.rules)
    return {
        **d,
        "ball_filter": "on the pitch (largest grass area) + grass around it + size vs players; "
                       f"jumps > 40 m/s rejected; held up to {cfg.ball_max_gap_s:g} s when unseen",
        "teams": "jersey colour k-means (3 clusters: 2 teams + referees); a team counts after 3 agreeing votes",
        "camera": "pan compensation (phase correlation)" if cfg.compensate_camera else "off",
        "events": f"{cfg.rules}: {rules}",
    }


def create_app(detector_factory: Callable[[], Detector], cfg: FootballConfig | None = None,
               llm_factory: Callable[[], object] | None = None, metrics_interval_s: float = 1.0,
               batch_size: int = 1, keyframe_every: int = 1,
               fill_factory: Callable[[], Detector] | None = None):
    """``llm_factory`` (needed for rules="llm") returns an LLMEventDetector per viewer.

    Every ``metrics_interval_s`` the page also gets {"type": "metrics", ...}: CPU / memory / GPU
    sampled on a background thread, pipeline timings, queue sizes, the detection strategy and
    this machine's configuration (0 turns it off).

    ``batch_size`` > 1: frames already waiting are detected together in one GPU call (up to
    that many), which raises throughput on a GPU at the cost of a little latency.

    ``keyframe_every`` > 1 (for the delayed view): the detector runs on every Nth frame only and
    the frames between are filled in once the next keyframe is detected (see keyframes.py).
    ``fill_factory`` adds a fast detector on every frame for players and ball candidates."""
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
        llm = llm_factory() if cfg.rules == "llm" and llm_factory is not None else None
        send_lock = asyncio.Lock()
        llm_tasks: set[asyncio.Task] = set()

        async def send(text: str) -> None:
            async with send_lock:
                await socket.send_text(text)

        async def judge(batch) -> None:
            start = time.monotonic()
            try:
                events = await llm.decide(batch)
            except Exception as e:
                log.warning("LLM call failed: %r", e)
                await send(json.dumps({"type": "error", "fatal": False, "source": "llm", "message": f"LLM call failed: {type(e).__name__}: {e}"}))
                return
            ms = (time.monotonic() - start) * 1000
            for ev in events:
                log.info("[%7.2fs] %s (LLM %.0f ms)", ev.t, ev.text, ms)
            await send(json.dumps({"type": "events", "events": [e.to_dict() for e in events], "llm_ms": round(ms),
                                   "window": [batch[0].t, batch[-1].t]}, default=_to_builtin))
        # Live (delay 0): keep only the newest frame. Delayed view: the page shows the video
        # `delay` seconds late, so the server can work through a backlog of that length.
        delay = _num(socket.query_params.get("delay"), 0.0)
        fps = _num(socket.query_params.get("fps"), 10.0)
        queue: DropOldestQueue[tuple[bytes, float]] = DropOldestQueue(max(1, int(delay * fps * 0.8)))
        received = 0
        stats = PipelineStats()
        busy = [0]  # frames being decoded / detected / analysed right now (or waiting for their keyframe)
        counts = [0, 0]  # frames analysed and sent, frames decoded
        filler = KeyframeFiller(players_from_fill=fill_factory is not None)
        fill_detector = await asyncio.to_thread(fill_factory) if keyframe_every > 1 and fill_factory else None
        mon = await asyncio.to_thread(get_monitor)
        plan = strategy(detector, cfg)
        plan["gpu_batch"] = f"up to {batch_size} waiting frames per detector call" if batch_size > 1 else "1 frame per call"
        if keyframe_every > 1:
            plan["keyframes"] = (f"detector on every {keyframe_every}th frame; frames between filled in from both sides"
                                 + (f", players and ball candidates from {fill_detector.describe().get('detector', 'the fill detector')}"
                                    f" every frame (keyframe detector wins on the ball)" if fill_detector else
                                    " (straight lines between keyframes)") + "; needs the page's Delay > 0")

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

        async def detect_items(items, first_index):
            """Decode and detect one or more frames; several go to the GPU in one batch."""
            c0 = time.perf_counter()
            frames = [await asyncio.to_thread(decode_message, data, first_index + i) for i, (data, _) in enumerate(items)]
            c1 = time.perf_counter()
            if len(frames) > 1 and hasattr(detector, "detect_batch"):
                dets = await asyncio.to_thread(detector.detect_batch, frames)
            else:
                dets = [await asyncio.to_thread(detector.detect, f) for f in frames]
            c2 = time.perf_counter()
            n = len(frames)
            return frames, dets, (c1 - c0) * 1e3 / n, (c2 - c1) * 1e3 / n

        async def finish(frame, dets, arrived, decode_ms, detect_ms, key=True) -> None:
            """Analyse one detected (or filled-in) frame and send its result to the page."""
            try:
                c2 = time.perf_counter()
                r = analyzer.process(frame, dets)
                if key:
                    feed_back(detector, r)
                counts[0] += 1
                c3 = time.perf_counter()
                msg = result_message(analyzer, r, (time.monotonic() - arrived) * 1000, queue.dropped,
                                     counts[0], getattr(detector, "last_window", None))
                text = json.dumps(msg, default=_to_builtin)
                c4 = time.perf_counter()
                stats.frame_done({"decode_ms": decode_ms, "detect_ms": detect_ms, **analyzer.timings,
                                  "serialize_ms": (c4 - c3) * 1e3,
                                  "total_ms": decode_ms + detect_ms + (c4 - c2) * 1e3},
                                 (time.monotonic() - arrived) * 1000)
                batch = (llm.add(frame.timestamp, r.positions, r.ball)
                         if llm is not None and analyzer.mapper.ready else None)
            except Exception as e:
                log.exception("frame failed")
                await send(json.dumps({"type": "error", "fatal": False, "message": f"{type(e).__name__}: {e}"}))
                return
            busy[0] = max(0, busy[0] - 1)
            for ev in r.events:
                log.info("[%7.2fs] %s", ev.t, ev.text)
            await send(text)
            if batch:
                t = asyncio.create_task(judge(batch))
                llm_tasks.add(t)
                t.add_done_callback(llm_tasks.discard)

        async def worker() -> None:
            while True:
                try:
                    items = await queue.get_upto(max(1, batch_size))
                except QueueClosed:
                    return
                busy[0] = len(items)
                try:
                    frames, dets_all, decode_ms, detect_ms = await detect_items(items, counts[1])
                    counts[1] += len(frames)
                except Exception as e:  # a bad frame must not kill the session, and must be visible
                    log.exception("frame failed")
                    await send(json.dumps({"type": "error", "fatal": False, "message": f"{type(e).__name__}: {e}"}))
                    busy[0] = 0
                    continue
                for frame, dets, (_, arrived) in zip(frames, dets_all, items):
                    await finish(frame, dets, arrived, decode_ms, detect_ms)
                busy[0] = 0

        async def keyframe_worker() -> None:
            """Detector on every ``keyframe_every``-th frame; the frames between wait for the next
            keyframe and are filled in from both sides (and from the fill detector, if any)."""
            arrived_at: dict[int, tuple[float, float, float]] = {}
            while True:
                try:
                    items = await queue.get_upto(1)
                except QueueClosed:
                    return
                for data, arrived in items:
                    try:
                        c0 = time.perf_counter()
                        frame = await asyncio.to_thread(decode_message, data, counts[1])
                        c1 = time.perf_counter()
                        is_key = counts[1] % keyframe_every == 0
                        counts[1] += 1
                        fill = await asyncio.to_thread(fill_detector.detect, frame) if fill_detector else None
                        if is_key:
                            dets = await asyncio.to_thread(detector.detect, frame)
                            if fill is not None:
                                dets = merge_ball(fill, dets)
                        c2 = time.perf_counter()
                        arrived_at[frame.index] = (arrived, (c1 - c0) * 1e3, (c2 - c1) * 1e3)
                        ready = filler.add_key(frame, dets) if is_key else filler.add_between(frame, fill)
                    except Exception as e:
                        log.exception("frame failed")
                        await send(json.dumps({"type": "error", "fatal": False, "message": f"{type(e).__name__}: {e}"}))
                        continue
                    busy[0] = filler.waiting + len(ready)
                    for f, d in ready:
                        arr, dec, det = arrived_at.pop(f.index, (arrived, 0.0, 0.0))
                        await finish(f, d, arr, dec, det, key=f.index == frame.index)
                    busy[0] = filler.waiting

        def on_worker_done(t: asyncio.Task) -> None:
            if not t.cancelled() and t.exception() is not None:
                log.error("analysis stopped: %r", t.exception())

        task = asyncio.create_task(keyframe_worker() if keyframe_every > 1 else worker())
        task.add_done_callback(on_worker_done)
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
            task.cancel()
            if reporter is not None:
                reporter.cancel()
            for t in list(llm_tasks):
                t.cancel()
            log.info("viewer left: %d frames received, %d dropped", received, queue.dropped)

    return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="videoanalyser-live", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detector", choices=["yolo", "rtdetr", "rfdetr"], default="yolo",
                   help="yolo (default, fastest), rtdetr (RT-DETR-L, transformer, FP16 on mps, slower) or rfdetr (RF-DETR: more accurate on small objects, slower; "
                        "pip install 'videoanalyser[rfdetr]')")
    p.add_argument("--weights", default=None, help="YOLO weights (default yolo11n.pt) or an RF-DETR checkpoint")
    p.add_argument("--rfdetr-size", choices=["nano", "small", "medium", "base", "large"], default="medium",
                   help="RF-DETR model size (with --detector rfdetr)")
    p.add_argument("--rfdetr-resolution", type=int, default=None, help="RF-DETR input size (default: the model's)")
    p.add_argument("--imgsz", type=int, default=None,
                   help="detector input size (default 1280 for YOLO, the ball needs it; 640 for RT-DETR)")
    p.add_argument("--rules", choices=["nearest", "quick", "possession", "llm"], default="nearest",
                   help="nearest: shortest player-to-ball line per frame (default); quick: owner + motion rules; llm: an LLM decides from batches of positions")
    p.add_argument("--search", choices=["full", "window", "focus"], default="full",
                   help="full: whole frame at --imgsz every frame (default); window: only a zoom window around the ball (faster); focus: whole frame at 640 + ball window")
    p.add_argument("--llm-base-url", default="http://localhost:8001/v1", help="OpenAI-compatible endpoint (vLLM, Ollama, OpenAI ...)")
    p.add_argument("--llm-model", default="Qwen/Qwen2.5-7B-Instruct", help="model name at that endpoint")
    p.add_argument("--llm-window", type=float, default=2.5, help="seconds of positions per LLM call")
    p.add_argument("--llm-every", type=float, default=2.0, help="seconds between LLM calls")
    p.add_argument("--llm-fps", type=float, default=5.0, help="frames per second sent to the LLM")
    p.add_argument("--ball-conf", type=float, default=None,
                   help="min confidence for ball detections (default 0.05 for YOLO, 0.4 for RT-DETR)")
    p.add_argument("--device", default="auto", help="auto (default), cpu, mps (Apple Silicon) or a CUDA id like 0")
    p.add_argument("--batch", type=int, default=1,
                   help="detect up to this many waiting frames in one GPU call (2-4 lets a bigger model keep the "
                        "frame rate; see videoanalyser-bench)")
    p.add_argument("--fp16", action="store_true", help="FP16 on Apple mps for YOLO too (faster; on by default for CUDA and for RT-DETR)")
    p.add_argument("--fp32", action="store_true", help="turn off FP16 (CUDA, or RT-DETR on mps)")
    p.add_argument("--keyframe-every", type=int, default=1,
                   help="run the detector on every Nth frame only and fill in the frames between from both sides "
                        "(needs the page's Delay; e.g. --detector rtdetr --keyframe-every 3)")
    p.add_argument("--fill-weights", default=None,
                   help="with --keyframe-every: a fast YOLO (e.g. yolo11n.pt) on every frame for players and ball "
                        "candidates; the keyframe detector wins on the ball")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    for f, v in vars(EventThresholds()).items():
        p.add_argument("--" + f.replace("_", "-"), type=float, default=v)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    import uvicorn

    from .detector import make_detector

    th = EventThresholds(**{f: getattr(a, f) for f in vars(EventThresholds())})
    search = a.search
    llm_factory = None
    if a.rules == "llm":
        from ..backends.openai_compat import OpenAICompatibleBackend
        from .llm_events import LLMEventDetector

        backend = OpenAICompatibleBackend(base_url=a.llm_base_url, model=a.llm_model)
        llm_factory = lambda: LLMEventDetector(backend, window_s=a.llm_window, stride_s=a.llm_every,  # noqa: E731
                                               llm_fps=a.llm_fps)
        print(f"  LLM: {a.llm_model} at {a.llm_base_url}")
    app = create_app(lambda: make_detector(a.detector, a.weights, imgsz=a.imgsz, ball_conf=a.ball_conf, device=a.device,
                                           search=search, rfdetr_size=a.rfdetr_size,
                                           rfdetr_resolution=a.rfdetr_resolution, half=True if a.fp16 else False if a.fp32 else None),
                     FootballConfig(thresholds=th, rules=a.rules), llm_factory, batch_size=a.batch,
                     keyframe_every=max(1, a.keyframe_every),
                     fill_factory=(lambda: make_detector("yolo", a.fill_weights, device=a.device, search="full"))
                     if a.fill_weights and a.keyframe_every > 1 else None)
    host = 'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host
    query = "/?delay=12" if a.keyframe_every > 1 else ""  # keyframes need the delayed view
    print(f"\n  Open http://{host}:{a.port}{query} in Chrome or Edge\n")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
