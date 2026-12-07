"""videoanalyser-train: train the wider ball model on windows collected while watching.

The model is yolo11n with its fine 80x80 layer widened from 64 to 256 channels (the layer
where a small ball still has pixels), and two classes: player and ball. The first run
starts from yolo11n's trained weights wherever the shapes still fit (everything except the
widened layer, the layers it feeds and the class outputs); every later run continues from
the previous result, so the model keeps learning as you collect more matches.

    videoanalyser-live --collect ~/football-data           # watch matches; ball windows are saved
    videoanalyser-train --data ~/football-data --epochs 20  # when you are not watching
    videoanalyser-live --ball-weights ~/football-data/models/latest.pt
"""

from __future__ import annotations

import argparse
import copy
import logging
import os
import shutil
from pathlib import Path

log = logging.getLogger(__name__)

P3_LAYER = 16  # yolo11 head index of the 80x80 C3k2 (output of the fine level)


def wide_config(width: int = 256, nc: int = 2) -> dict:
    """yolo11n's layout with the fine (P3) layer ``width`` channels wide and ``nc`` classes."""
    import ultralytics
    import yaml

    base = Path(os.path.dirname(ultralytics.__file__)) / "cfg/models/11/yolo11.yaml"
    cfg = copy.deepcopy(yaml.safe_load(base.read_text()))
    cfg["scale"], cfg["nc"] = "n", nc
    width_mult = cfg["scales"]["n"][1]
    head_i = P3_LAYER - len(cfg["backbone"])
    cfg["head"][head_i][3] = [int(width / width_mult), False]  # yaml widths are scaled by 0.25 for "n"
    return cfg


def build_wide_model(base_weights: str = "yolo11n.pt", width: int = 256):
    """The wider model, with ``base_weights`` copied into every layer whose shape still fits."""
    import tempfile

    import yaml
    from ultralytics import YOLO

    with tempfile.NamedTemporaryFile("w", suffix="-yolo11n-wide.yaml", delete=False) as f:
        yaml.safe_dump(wide_config(width), f)
    model = YOLO(f.name, task="detect")
    if base_weights:
        model.load(base_weights)  # copies the tensors whose names and shapes match
    return model


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="videoanalyser-train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder filled by videoanalyser-live --collect")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=8, help="lower it if memory runs out (8 GB Mac: 4-8)")
    p.add_argument("--device", default=None, help="mps, cpu or a CUDA id (default: best available)")
    p.add_argument("--fresh", action="store_true", help="start again from yolo11n instead of the last result")
    p.add_argument("--base", default="yolo11n.pt", help="weights to start from on the first run")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from .collect import write_data_yaml
    from .detector import resolve_device

    root = Path(a.data).expanduser()
    n_train = len(list((root / "images" / "train").glob("*.jpg")))
    n_val = len(list((root / "images" / "val").glob("*.jpg")))
    if n_train < 10 or n_val < 1:
        print(f"Only {n_train} training and {n_val} validation windows in {root}. "
              "Collect more with videoanalyser-live --collect first.")
        return 1
    data = write_data_yaml(root)
    models = root / "models"
    models.mkdir(exist_ok=True)
    latest = models / "latest.pt"
    if latest.exists() and not a.fresh:
        from ultralytics import YOLO

        print(f"Continuing from {latest}")
        model = YOLO(str(latest), task="detect")
    else:
        print(f"Starting from {a.base} (fine layer widened to 256 channels)")
        model = build_wide_model(a.base)
    device = resolve_device(a.device)
    print(f"Training on {n_train} windows ({n_val} for validation), {a.epochs} epochs, device {device}")
    model.train(data=str(data), epochs=a.epochs, imgsz=640, batch=a.batch, device=device,
                project=str(models), name="run", exist_ok=False, mosaic=0.0, fliplr=0.5,
                plots=False, verbose=False)
    best = Path(model.trainer.best)
    if best.exists():
        if latest.exists():
            shutil.copy2(latest, models / "previous.pt")
        shutil.copy2(best, latest)
        m = model.trainer.metrics or {}
        print(f"Saved {latest}  (validation mAP50 {m.get('metrics/mAP50(B)', float('nan')):.3f})")
        print(f"Use it: videoanalyser-live --ball-weights {latest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
