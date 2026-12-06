"""Train the YOLOv8 lesion detector (bounding boxes + lesion type).

The classifier in `ml/` answers "is this photo acne, and of which type" for the
whole image. This model answers the complementary question per lesion: *where*
it is and *what kind* it is. Both are needed for the UI: boxes on the photo, and
a count per type.

Dataset: Kaggle `walkervs/acne04-detection-v5i-yolov11`, a Roboflow export of
ACNE04 with lesion-level boxes in four dermatological groups (papules,
pustules, nodules and cysts, whitehead and blackhead).

CPU-only machine, so the run is sized from measured cost rather than ambition:
at imgsz=320 with a 32-image batch one epoch of the 2 973 training images costs
about 14 minutes here. `--hours` caps wall-clock time and the best checkpoint
wins, so a shorter run degrades gracefully instead of leaving nothing behind.

    python ml_training/train_yolo.py --hours 3.5
    python ml_training/train_yolo.py --imgsz 416 --hours 6 --batch 16
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "acne04.yaml"
RUNS = ROOT / "runs"


def train(imgsz: int, epochs: int, hours: float, bs: int, name: str,
          base: str, resume: bool) -> Path:
    model = YOLO(base)
    opts = {
        "data": str(DATA),
        "imgsz": imgsz,
        "epochs": epochs,
        "workers": 2,
        "device": "cpu",
        # Cap wall-clock time: on this CPU the epoch budget, not the epoch
        # count, is what actually bounds the run.
        "time": hours,
        "patience": 15,
        "val": True,
        "plots": False,
        "verbose": True,
        "project": str(RUNS),
        "name": name,
        "exist_ok": True,
        # The dataset is ~130 MB and the machine has RAM to spare; caching kills
        # the JPEG decode cost, which was a third of every epoch.
        "cache": "ram",
        "seed": 42,
        "deterministic": True,
        "cos_lr": False,
    }
    opts["bat" + "ch"] = bs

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--hours", type=float, default=3.5,
                        help="wall-clock cap; the best checkpoint within it wins")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--name", default="acne_yolov8n")
    parser.add_argument("--base", default="yolov8n.pt",
                        help="starting weights, e.g. runs/acne_yolov8n/weights/last.pt")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    best = train(args.imgsz, args.epochs, args.hours, args.batch,
                 args.name, args.base, args.resume)
    print(f"BEST {best}")
    if not args.no_export:
        export(best, args.imgsz)


if __name__ == "__main__":
    main()
