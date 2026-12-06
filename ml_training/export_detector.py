"""Evaluate the trained detector on the held-out split, export it, record metrics.

One step so the numbers on the Penelitian page and the weights the app serves can
never drift apart: the JSON is written from the same checkpoint that produced the
ONNX file.

    python ml_training/export_detector.py
    python ml_training/export_detector.py --weights runs/acne_yolo320/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from dataset_config import dataset_yaml

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
WEIGHTS = PROJECT / "ml" / "weights"
RESULTS = ROOT / "results"


def evaluate(model, imgsz: int, device: str) -> dict:
    """Per-class and overall box metrics on the test split."""
    metrics = model.val(data=str(dataset_yaml()), split="test", imgsz=imgsz,
                        device=device, plots=False, verbose=False)
    box = metrics.box
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))

    per_class = []
    for index, ap in zip(box.ap_class_index, box.maps):
        per_class.append({"name": names[int(index)], "map50_95": round(float(ap), 4)})

    return {
        "imgsz": imgsz,
        "split": "test",
        "map50": round(float(box.map50), 4),
        "map50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "per_class": per_class,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",
                        default=str(ROOT / "runs" / "acne_yolo320" / "weights" / "best.pt"))
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--device", default="auto", help="'auto' | 'cpu' | '0'")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    weights = Path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"missing checkpoint: {weights}")

    model = YOLO(str(weights))

    device = args.device
    if device == "auto":
        import torch
        device = "0" if torch.cuda.is_available() else "cpu"

    if not args.skip_eval:
        summary = evaluate(model, args.imgsz, device)
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "yolo.json").write_text(json.dumps(summary, indent=2))
        print(f"mAP50={summary['map50']:.4f}  mAP50-95={summary['map50_95']:.4f}  "
              f"P={summary['precision']:.4f}  R={summary['recall']:.4f}")
        for row in summary["per_class"]:
            print(f"  {row['name']:<26} mAP50-95={row['map50_95']:.4f}")

    onnx_path = Path(model.export(format="onnx", imgsz=args.imgsz, opset=12,
                                  simplify=True, dynamic=False))
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    target = WEIGHTS / "yolo_lesions.onnx"
    shutil.copyfile(onnx_path, target)

    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    (WEIGHTS / "yolo_lesions.json").write_text(
        json.dumps({"imgsz": args.imgsz, "names": {int(k): v for k, v in names.items()}},
                   indent=2)
    )
    print(f"EXPORTED {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
