"""videoanalyser-football: detect passes, dribbles and interceptions in a match video."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from ..config import SamplerConfig
from ..sampler import VideoFileSource
from .analyzer import run_football
from .config import EventThresholds, FootballConfig
from .overlay import VideoWriter, to_json, to_webvtt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="videoanalyser-football", description=__doc__)
    p.add_argument("source", help="video file, camera index or stream URL")
    p.add_argument("--detector", choices=["yolo", "rtdetr", "rfdetr"], default="yolo",
                   help="yolo (default, fastest), rtdetr (RT-DETR-L, transformer, FP16 on mps, slower) or rfdetr (RF-DETR: more accurate on small objects, slower; "
                        "pip install 'videoanalyser[rfdetr]')")
    p.add_argument("--weights", default=None, help="YOLO weights (default yolo11m.pt) or an RF-DETR checkpoint")
    p.add_argument("--rfdetr-size", choices=["nano", "small", "medium", "base", "large"], default="medium",
                   help="RF-DETR model size (with --detector rfdetr)")
    p.add_argument("--rfdetr-resolution", type=int, default=None, help="RF-DETR input size (default: the model's)")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--realtime", action="store_true", help="live mode: drop stale frames to stay current")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--rules", choices=["nearest", "quick", "possession"], default="nearest",
                   help="nearest: shortest player-to-ball line per frame (default); quick: owner + motion rules")
    p.add_argument("--search", choices=["full", "window", "focus"], default="full",
                   help="full: whole frame at --imgsz every frame (default); window: only a zoom window around the ball (faster); focus: whole frame at 640 + ball window")
    p.add_argument("--ball-conf", type=float, default=None,
                   help="min confidence for ball detections (default 0.05 for YOLO, 0.4 for RT-DETR)")
    p.add_argument("--device", default="auto", help="auto (default), cpu, mps (Apple Silicon) or a CUDA id like 0")
    p.add_argument("--out-video", help="write annotated video (mp4)")
    p.add_argument("--out-vtt", help="write events as WebVTT captions for a web player")
    p.add_argument("--out-json", help="write events as JSON")
    p.add_argument("--commentary", action="store_true", help="LLM commentary via an OpenAI-compatible server")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--llm-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    for f, v in vars(EventThresholds()).items():
        p.add_argument("--" + f.replace("_", "-"), type=float, default=v)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from .detector import make_detector

    th = EventThresholds(**{f: getattr(a, f) for f in vars(EventThresholds())})
    cfg = FootballConfig(sampler=SamplerConfig(a.fps, a.width, None, a.realtime, a.max_frames), thresholds=th, rules=a.rules)
    detector = make_detector(a.detector, a.weights, ball_conf=a.ball_conf, device=a.device, search=a.search,
                             rfdetr_size=a.rfdetr_size, rfdetr_resolution=a.rfdetr_resolution,
                             default_yolo="yolo11m.pt")
    writer = VideoWriter(a.out_video, a.fps) if a.out_video else None
    source = VideoFileSource(int(a.source) if a.source.isdigit() else a.source)

    async def go():
        commentator = None
        if a.commentary:
            from ..backends import OpenAICompatibleBackend
            from .commentary import Commentator

            backend = OpenAICompatibleBackend(base_url=a.base_url, model=a.llm_model)
            commentator = Commentator(backend)
            async with backend:
                return await run_football(source, detector, cfg, writer=writer, commentator=commentator)
        return await run_football(source, detector, cfg, writer=writer)

    report = asyncio.run(go())
    if a.out_vtt:
        with open(a.out_vtt, "w") as f:
            f.write(to_webvtt(report.events, cfg.event_display_s))
    if a.out_json:
        with open(a.out_json, "w") as f:
            f.write(to_json(report.events))
    summary = {k: v for k, v in report.to_dict().items() if k != "events"}
    counts: dict[str, int] = {}
    for e in report.events:
        counts[e.kind.value] = counts.get(e.kind.value, 0) + 1
    json.dump({**summary, "event_counts": counts}, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
