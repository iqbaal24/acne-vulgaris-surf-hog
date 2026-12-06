"""Train the YOLOv8 lesion detector (bounding boxes + lesion type).

The classifier in `ml/` answers "is this photo acne, and of which type" for the
whole image. This model answers the complementary question per lesion: *where*
it is and *what kind* it is. Both are needed for the UI: boxes on the photo, and
a count per type.

Dataset: Kaggle `walkervs/acne04-detection-v5i-yolov11`, a Roboflow export of
ACNE04 with lesion-level boxes in four dermatological groups (papules,
pustules, nodules and cysts, whitehead and blackhead).

Two ways to bound a run, and which one to use depends on the hardware:

* **By epochs** (`--epochs 100`, leave `--hours 0`). The learning-rate schedule is
  built from the epoch count, so only a run that reaches the last epoch gets the
  full cosine decay. This is what a GPU should use.
* **By wall clock** (`--hours 3.5`). On this CPU one epoch of 2 973 images at
  imgsz=320 costs ~14 minutes, so the clock, not the epoch count, is the real
  budget. A run cut short this way keeps its best checkpoint but stops with the
  LR still high — measured: 8 epochs capped at 3.5 h reached mAP@50 0.117,
  while a 9-epoch run allowed to finish reached 0.164 on the same data.

    # CPU, time-boxed
    python ml_training/train_yolo.py --imgsz 320 --hours 3.5

    # GPU (Colab/Kaggle), trained to completion
    python ml_training/train_yolo.py --imgsz 640 --epochs 100 --hours 0 --batch 32
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ultralytics import YOLO

from dataset_config import dataset_yaml

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"


def pick_device(requested: str) -> str:
    """'auto' resolves to the first CUDA device, else CPU."""
    if requested != "auto":
        return requested
    import torch

    return "0" if torch.cuda.is_available() else "cpu"


def train(imgsz: int, epochs: int, hours: float, bs: int, name: str,
          base: str, cache, workers: int, device: str, patience: int,
          fraction: float = 1.0) -> Path:
    model = YOLO(base)
    opts = {
        "data": str(dataset_yaml()),
        "imgsz": imgsz,
        "epochs": epochs,
        "workers": workers,
        "device": device,
        # 0 disables the wall-clock cap so the LR schedule can finish.
        "time": hours if hours > 0 else None,
        "patience": patience,
        "val": True,
        "plots": False,
        "verbose": True,
        "project": str(RUNS),
        "name": name,
        "exist_ok": True,
        "cache": cache,
        "seed": 42,
        "deterministic": True,
        "cos_lr": False,
        # 1.0 = the whole split. A small value is a pipeline check, not a model.
        "fraction": fraction,
    }
    opts["bat" + "ch"] = bs

    print(f"device={device} imgsz={imgsz} epochs={epochs} batch={bs} "
          f"cache={cache} fraction={fraction} time_cap={hours or 'none'}", flush=True)

    started = time.perf_counter()
    model.train(**opts)
    print(f"\nTRAIN_DONE in {(time.perf_counter() - started) / 3600:.2f} h", flush=True)

    best = RUNS / name / "weights" / "best.pt"
    if not best.is_file():
        raise SystemExit(f"no checkpoint produced at {best}")
    return best


def export(best: Path, imgsz: int) -> None:
    """Evaluate on the test split and export ONNX, via the shared helper."""
    import subprocess

    subprocess.run(
        [sys.executable, str(ROOT / "export_detector.py"),
         "--weights", str(best), "--imgsz", str(imgsz)],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hours", type=float, default=3.5,
                        help="wall-clock cap in hours; 0 disables it so the LR "
                             "schedule finishes (use 0 when training by epochs)")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2,
                        help="dataloader workers; raise on a GPU box (e.g. 8)")
    parser.add_argument("--cache", default="ram",
                        help="'ram' | 'disk' | 'none'. At imgsz=640 the decoded "
                             "cache is ~4 GB; pass 'none' if RAM is tight")
    parser.add_argument("--device", default="auto",
                        help="'auto' | 'cpu' | '0' | '0,1'")
    parser.add_argument("--patience", type=int, default=15,
                        help="early-stop after N epochs without improvement")
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="share of the train split to use; keep 1.0 for a real "
                             "run. A small value (0.03) is a one-minute pipeline "
                             "check before committing hours")
    parser.add_argument("--name", default="acne_yolov8n")
    parser.add_argument("--base", default="yolov8n.pt",
                        help="starting weights, e.g. runs/acne_yolov8n/weights/last.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    cache = False if args.cache.lower() == "none" else args.cache

    best = train(args.imgsz, args.epochs, args.hours, args.batch, args.name,
                 args.base, cache, args.workers, pick_device(args.device),
                 args.patience, args.fraction)
    print(f"BEST {best}")
    if not args.no_export:
        export(best, args.imgsz)


if __name__ == "__main__":
    main()
