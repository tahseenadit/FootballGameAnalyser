"""videoanalyser-football: label passes, dribbles and interceptions in a match video file."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from ..config import SamplerConfig
from ..sampler import VideoFileSource
from .analyzer import run_football
from .config import FootballConfig
from .overlay import VideoWriter, to_json, to_webvtt


def add_detector_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--weights", default="yolo11n.pt", help="YOLO weights (default yolo11n.pt)")
    p.add_argument("--ball-weights", default=None,
                   help="a model for the ball window only, e.g. yolo11s.pt (players stay on --weights)")
    p.add_argument("--zoom", type=float, default=2.0, help="ball window enlargement (default 2)")
    p.add_argument("--ball-conf", type=float, default=0.25, help="min ball confidence in the zoomed window (default 0.25)")
    p.add_argument("--device", default="auto", help="auto (default), cpu, mps (Apple Silicon) or a CUDA id like 0")
    p.add_argument("--fp16", action="store_true", help="FP16 on Apple mps too (on by default for CUDA)")
    p.add_argument("--fp32", action="store_true", help="turn off FP16 on CUDA")


def detector_from_args(a):
    from .detector import ZoomDetector

    return ZoomDetector(a.weights, ball_weights=a.ball_weights, ball_conf=a.ball_conf, zoom=a.zoom, device=a.device,
                        half=True if a.fp16 else False if a.fp32 else None)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="videoanalyser-football", description=__doc__)
    p.add_argument("source", help="video file, camera index or stream URL")
    add_detector_args(p)
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--realtime", action="store_true", help="live mode: drop stale frames to stay current")
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument("--out-video", help="write annotated video (mp4)")
    p.add_argument("--out-vtt", help="write events as WebVTT captions for a web player")
    p.add_argument("--out-json", help="write events as JSON")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = FootballConfig(sampler=SamplerConfig(a.fps, a.width, None, a.realtime, a.max_frames))
    detector = detector_from_args(a)
    writer = VideoWriter(a.out_video, a.fps) if a.out_video else None
    source = VideoFileSource(int(a.source) if a.source.isdigit() else a.source)
    report = asyncio.run(run_football(source, detector, cfg, writer=writer))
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
    json.dump({**summary, "event_counts": counts, "detector": detector.stats}, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
