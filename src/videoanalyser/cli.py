from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from .backends import create_backend
from .config import PipelineConfig, SamplerConfig, SchedulerConfig, TokenModel
from .pipeline import run_pipeline
from .sampler import SyntheticSource, VideoFileSource


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="videoanalyser", description=__doc__)
    p.add_argument("source", help="video file, camera index (e.g. 0), stream URL, or 'synthetic'")
    g = p.add_argument_group("sampler")
    g.add_argument("--fps", type=float, default=2.0)
    g.add_argument("--width", type=int, default=224, help="downscaled width")
    g.add_argument("--height", type=int, default=None, help="downscaled height (default keeps aspect)")
    g.add_argument("--realtime", action="store_true", help="release frames on the source clock")
    g.add_argument("--max-frames", type=int, default=None)
    g = p.add_argument_group("queue / scheduler")
    g.add_argument("--queue-size", type=int, default=10)
    g.add_argument("--frames-per-request", type=int, default=1, help="1 = Approach B; 2-3 = motion-aware")
    g.add_argument("--max-concurrent", type=int, default=4)
    g.add_argument("--token-budget", type=int, default=4096)
    g.add_argument("--max-output-tokens", type=int, default=8)
    g.add_argument("--patch-size", type=int, default=14)
    g.add_argument("--merge", type=int, default=1, help="spatial patch merge factor (Qwen2-VL: 2)")
    g.add_argument("--tokens-per-frame", type=int, default=None, help="measured override")
    g = p.add_argument_group("backend")
    g.add_argument("--backend", choices=["openai", "vllm", "mock"], default="openai")
    g.add_argument("--base-url", default="http://localhost:8000/v1")
    g.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    g.add_argument("--summarize", action="store_true", help="temporal LLM summaries via the same backend")
    g.add_argument("--window", type=int, default=8)
    p.add_argument("--json", action="store_true", help="print the full report as JSON")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(message)s")
    cfg = PipelineConfig(
        sampler=SamplerConfig(a.fps, a.width, a.height, a.realtime, a.max_frames),
        scheduler=SchedulerConfig(
            frames_per_request=a.frames_per_request,
            max_concurrent_requests=a.max_concurrent,
            visual_token_budget=a.token_budget,
            max_output_tokens=a.max_output_tokens,
        ),
        tokens=TokenModel(a.patch_size, a.merge, tokens_per_frame_override=a.tokens_per_frame),
        queue_size=a.queue_size,
        temporal_window=a.window,
    )
    if a.source == "synthetic":
        source = SyntheticSource()
    else:
        source = VideoFileSource(int(a.source) if a.source.isdigit() else a.source)
    backend = create_backend(a.backend, base_url=a.base_url, model=a.model)

    def show(d):
        if not a.json:
            print(f"[{d.timestamp:7.2f}s] #{d.index:<5} {d.text}", flush=True)

    async def go():
        async with backend:
            return await run_pipeline(source, backend, cfg, summarizer=backend if a.summarize else None, on_description=show)

    report = asyncio.run(go())
    out = report.to_dict()
    if a.json:
        json.dump(out, sys.stdout, indent=2)
        print()
    else:
        print("\nSegments:")
        for s in out["segments"]:
            print(f"  {s['start']:7.2f}s - {s['end']:7.2f}s  {s['text']}  ({s['frames']} frames)")
        for s in out["summaries"]:
            print(f"  summary {s['start']:.1f}-{s['end']:.1f}s: {s['text']}")
        keys = ("frames_sampled", "frames_dropped", "frames_described", "requests", "failed_requests",
                "peak_tokens_in_flight", "peak_requests_in_flight", "mean_latency_s", "wall_time_s")
        print("\n" + "  ".join(f"{k}={out[k]}" for k in keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
