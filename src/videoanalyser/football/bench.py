"""Find the biggest detector your computer can run at the frame rate you want.

    videoanalyser-bench                                   # yolo11n/s/m, batch 1/2/4, on a sample frame
    videoanalyser-bench --image match.png --target-fps 20
    videoanalyser-bench --weights yolo11n.pt yolo11s.pt --batch 1 2 3

It times exactly what the live server does per frame (whole frame at --imgsz,
ByteTrack included), on this machine's GPU, and prints milliseconds per frame,
frames per second, and the extra wait a batch adds. Pick the biggest model whose
FPS meets the target, then run, e.g.:

    videoanalyser-live --weights yolo11s.pt --batch 2
"""

from __future__ import annotations

import argparse
import time

from PIL import Image

from ..frames import Frame


def sample_frame(path: str | None, width: int = 1280) -> Image.Image:
    if path:
        img = Image.open(path).convert("RGB")
        return img.resize((width, round(img.height * width / img.width)))
    from PIL import ImageDraw  # a plain pitch with a few players, if no screenshot is given

    img = Image.new("RGB", (width, round(width * 9 / 16)), (40, 140, 50))
    d = ImageDraw.Draw(img)
    for i in range(10):
        x = 80 + i * 115
        d.rectangle((x, 300 + (i % 3) * 60, x + 22, 360 + (i % 3) * 60), fill=(200, 30, 30) if i % 2 else (240, 240, 240))
    d.ellipse((600, 420, 610, 430), fill=(255, 255, 255))
    return img


def bench(detector, img: Image.Image, batch: int, seconds: float) -> float:
    """Average milliseconds per frame."""
    frames = [Frame(i, i / 25, img) for i in range(batch)]
    for _ in range(3):  # warm-up: first GPU calls compile kernels
        detector.detect_batch(frames) if batch > 1 else detector.detect(frames[0])
    n, start = 0, time.perf_counter()
    while time.perf_counter() - start < seconds or n < 3:
        detector.detect_batch(frames) if batch > 1 else detector.detect(frames[0])
        n += 1
    return (time.perf_counter() - start) * 1000 / (n * batch)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="videoanalyser-bench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", nargs="+", default=["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"])
    p.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--imgsz", type=int, default=None, help="default 1280 for YOLO, 640 for RT-DETR")
    p.add_argument("--image", help="a screenshot of your match (recommended); default: a drawn pitch")
    p.add_argument("--device", default="auto")
    p.add_argument("--fp16", action="store_true", help="measure with FP16 on Apple mps too")
    p.add_argument("--fp32", action="store_true", help="measure without FP16 (CUDA, or RT-DETR on mps)")
    p.add_argument("--target-fps", type=float, default=20.0, help="frame rate to keep (your current one)")
    p.add_argument("--seconds", type=float, default=4.0, help="measuring time per combination")
    a = p.parse_args(argv)

    from .detector import UltralyticsDetector

    img = sample_frame(a.image)
    rows = []
    print(f"{'model':<14}{'batch':>6}{'ms/frame':>10}{'fps':>8}{'batch wait':>12}  meets {a.target_fps:g} fps")
    for w in a.weights:
        det = None
        for b in a.batch:
            det = UltralyticsDetector(w, imgsz=a.imgsz, device=a.device, search="full",
                                      half=True if a.fp16 else False if a.fp32 else None, warmup=False)  # fresh tracker per run
            ms = bench(det, img, b, a.seconds)
            fps = 1000 / ms
            wait = (b - 1) * 1000 / a.target_fps  # the first frame of a batch waits for the others
            ok = fps >= a.target_fps
            rows.append((w, b, ms, fps, ok))
            print(f"{w:<14}{b:>6}{ms:>10.1f}{fps:>8.1f}{wait:>10.0f} ms  {'yes' if ok else 'no'}")
        if det is not None:
            print(f"{'':<14}device {det.device}{' FP16' if det.half else ''}")
    best = [r for r in rows if r[4]]
    if best:
        w, b, ms, fps, _ = max(best, key=lambda r: (a.weights.index(r[0]), -r[1]))
        print(f"\nBiggest model at >= {a.target_fps:g} fps: {w} with batch {b} ({fps:.1f} fps).")
        print(f"Run: videoanalyser-live --weights {w}" + (f" --batch {b}" if b > 1 else ""))
    else:
        print(f"\nNo combination reaches {a.target_fps:g} fps on this machine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
