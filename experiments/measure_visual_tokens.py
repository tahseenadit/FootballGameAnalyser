#!/usr/bin/env python3
"""Measure the *actual* visual-token count per frame resolution for one VLM.

Compares the measurement with the planning estimate N ~= H*W/P^2 and reports how
many frames fit in a token budget, so you can check whether downscaling really
buys temporal coverage for the chosen model (some models resize everything to a
fixed size, others use dynamic resolution, patch merging or tiling).

Two methods:

  processor  Offline, no GPU. Uses the model's Hugging Face processor and counts
             input_ids(prompt + image) - input_ids(prompt only).
             pip install 'videoanalyser[experiment]'

  server     Against a running vLLM (OpenAI-compatible) server. Uses
             usage.prompt_tokens(prompt + image) - usage.prompt_tokens(prompt only),
             and optionally measures latency/throughput per resolution with
             --requests/--concurrency (the real GPU-side effect).

Examples:
  python experiments/measure_visual_tokens.py processor --model Qwen/Qwen2-VL-2B-Instruct
  python experiments/measure_visual_tokens.py server --model Qwen/Qwen2-VL-2B-Instruct \
      --base-url http://localhost:8000/v1 --requests 32 --concurrency 8
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image

from videoanalyser.frames import Frame
from videoanalyser.tokens import estimate_visual_tokens

DEFAULT_SIZES = "112x112,224x224,336x336,448x448,672x672,224x126,448x252,896x504"
PROMPT = "Describe the main action in this frame in 2-3 words."


@dataclass
class Row:
    width: int
    height: int
    estimate: int  # ceil(H/P)*ceil(W/P)/merge^2
    measured: int | None
    ratio: float | None  # measured / estimate
    frames_in_budget: int | None  # budget // measured
    processed_size: str | None = None  # model-side resize, if reported
    p50_latency_s: float | None = None
    frames_per_s: float | None = None
    note: str = ""


def parse_sizes(s: str) -> list[tuple[int, int]]:
    out = []
    for part in s.split(","):
        w, h = part.lower().split("x")
        out.append((int(w), int(h)))
    return out


def test_image(w: int, h: int, seed: int = 0) -> Image.Image:
    # Noise rather than a flat colour, so no encoder can shortcut on uniform input.
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


# --------------------------------------------------------------------- processor


def measure_processor(args) -> list[Row]:
    try:
        from transformers import AutoProcessor
    except ImportError:
        sys.exit("processor method needs transformers: pip install 'videoanalyser[experiment]'")
    proc = AutoProcessor.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)

    def n_tokens(with_image: bool, img: Image.Image | None) -> tuple[int, str | None]:
        content = ([{"type": "image"}] if with_image else []) + [{"type": "text", "text": PROMPT}]
        text = proc.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True)
        inputs = proc(text=[text], images=[img] if with_image else None, return_tensors="np")
        processed = None
        if "image_grid_thw" in inputs:  # Qwen2/2.5-VL style dynamic resolution
            t, gh, gw = (int(x) for x in inputs["image_grid_thw"][0])
            p = getattr(getattr(proc, "image_processor", None), "patch_size", None) or 14
            processed = f"{gw * p}x{gh * p}"
        elif "pixel_values" in inputs and with_image:
            shape = inputs["pixel_values"].shape
            processed = "x".join(str(d) for d in shape[-2:][::-1]) + (f" ({shape[1]} tiles)" if len(shape) == 5 else "")
        return int(inputs["input_ids"].shape[-1]), processed

    base, _ = n_tokens(False, None)
    rows = []
    for w, h in parse_sizes(args.sizes):
        with_img, processed = n_tokens(True, test_image(w, h))
        rows.append(make_row(args, w, h, with_img - base, processed))
    return rows


# ------------------------------------------------------------------------ server


async def measure_server(args) -> list[Row]:
    from videoanalyser.backends.openai_compat import OpenAICompatibleBackend

    backend = OpenAICompatibleBackend(base_url=args.base_url, model=args.model, timeout_s=120)
    async with backend:
        base = await backend.generate([], PROMPT, 1)
        if base.prompt_tokens is None:
            sys.exit("server did not return usage.prompt_tokens; cannot measure")
        rows = []
        for w, h in parse_sizes(args.sizes):
            frame = Frame(0, 0.0, test_image(w, h))
            res = await backend.generate([frame], PROMPT, 1)
            row = make_row(args, w, h, res.prompt_tokens - base.prompt_tokens, None)
            if args.requests:
                row.p50_latency_s, row.frames_per_s = await throughput(backend, w, h, args)
            rows.append(row)
            print(f"  measured {w}x{h}", file=sys.stderr)
    return rows


async def throughput(backend, w: int, h: int, args) -> tuple[float, float]:
    sem = asyncio.Semaphore(args.concurrency)
    lat: list[float] = []

    async def one(i: int) -> None:
        async with sem:
            t = time.monotonic()
            await backend.generate([Frame(i, 0.0, test_image(w, h, seed=i))], PROMPT, args.max_output_tokens)
            lat.append(time.monotonic() - t)

    await one(args.requests)  # warm-up (extra seed)
    lat.clear()
    t0 = time.monotonic()
    await asyncio.gather(*(one(i) for i in range(args.requests)))
    return round(statistics.median(lat), 4), round(args.requests / (time.monotonic() - t0), 2)


# ----------------------------------------------------------------------- report


def make_row(args, w: int, h: int, measured: int, processed: str | None) -> Row:
    est = estimate_visual_tokens(h, w, args.patch_size, args.merge)
    note = ""
    if measured <= 4:
        note = "image tokens not expanded in input_ids (model expands internally?)"
    return Row(
        width=w,
        height=h,
        estimate=est,
        measured=measured,
        ratio=round(measured / est, 3) if est else None,
        frames_in_budget=args.budget // measured if measured > 0 else None,
        processed_size=processed,
        note=note,
    )


def print_table(rows: list[Row], args) -> None:
    print(f"\nModel: {args.model}   method: {args.method}   P={args.patch_size} merge={args.merge}   budget={args.budget}")
    hdr = f"{'input':>10} {'est H*W/P^2':>12} {'measured':>9} {'ratio':>6} {'frames/budget':>14} {'model input':>14}"
    if any(r.frames_per_s for r in rows):
        hdr += f" {'p50 lat s':>10} {'frames/s':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        line = (
            f"{r.width:>4}x{r.height:<5} {r.estimate:>12} {r.measured!s:>9} {r.ratio!s:>6} "
            f"{r.frames_in_budget!s:>14} {r.processed_size or '-':>14}"
        )
        if r.frames_per_s:
            line += f" {r.p50_latency_s:>10} {r.frames_per_s:>9}"
        if r.note:
            line += f"  ! {r.note}"
        print(line)
    sat = [r for r in rows if r.measured]
    if len({r.measured for r in sat}) == 1 and len(sat) > 1:
        print("\nAll resolutions give the same token count: this model resizes to a fixed size,"
              " so downscaling frames will NOT free token budget for more frames.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("method", choices=["processor", "server"])
    p.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    p.add_argument("--sizes", default=DEFAULT_SIZES, help="comma-separated WxH list")
    p.add_argument("--patch-size", type=int, default=14)
    p.add_argument("--merge", type=int, default=1, help="patch merge used for the *estimate* column")
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--requests", type=int, default=0, help="server: requests per size for throughput (0=skip)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-output-tokens", type=int, default=8)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--out", help="write results to .json or .csv")
    args = p.parse_args(argv)

    rows = measure_processor(args) if args.method == "processor" else asyncio.run(measure_server(args))
    print_table(rows, args)
    if args.out:
        data = [asdict(r) for r in rows]
        with open(args.out, "w", newline="") as f:
            if args.out.endswith(".csv"):
                wr = csv.DictWriter(f, fieldnames=list(data[0]))
                wr.writeheader()
                wr.writerows(data)
            else:
                json.dump({"model": args.model, "method": args.method, "rows": data}, f, indent=2)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
