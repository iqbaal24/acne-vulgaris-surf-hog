"""Check that the trained detector's ONNX export round-trips through ml/yolo.py.

Guards the seam between training and serving: if the export's tensor layout,
letterbox or NMS disagree with the web module, the app draws boxes in the wrong
place and nothing else complains. Run after any retrain.

    python ml_training/verify_detector.py [--weights runs/acne_yolo320/weights/best.pt]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from dataset_config import data_dir

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))

DATA = data_dir()
NAMES = ["nodules and cysts", "papules", "pustules", "whitehead and blackhead"]
PREVIEW = ROOT / "results" / "detector_preview.jpg"


def read_truth(label_path: Path) -> Counter:
    counts: Counter = Counter()
    if not label_path.is_file():
        return counts
    for line in label_path.read_text().strip().splitlines():
        if line.strip():
            counts[NAMES[int(float(line.split()[0]))]] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(ROOT / "runs" / "acne_yolo320" / "weights" / "best.pt"))
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=320)
    args = parser.parse_args()

    from ultralytics import YOLO

    weights = Path(args.weights)
    if not weights.is_file():
        raise SystemExit(f"missing checkpoint: {weights}")

    export_dir = ROOT / "runs" / "_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    onnx_path = Path(model.export(format="onnx", imgsz=args.imgsz, opset=12,
                                  simplify=True, dynamic=False))

    from ml import yolo as serving

    meta = Path(str(onnx_path).replace(".onnx", ".json"))
    import json
    names = {int(k): v for k, v in model.names.items()}
    meta.write_text(json.dumps({"imgsz": args.imgsz, "names": names}))

    detector = serving.YoloDetector.from_path(onnx_path)

    images = sorted((DATA / "test" / "images").glob("*.jpg"))[: args.samples]
    print(f"{'image':<46} {'pred':>5} {'true':>5}  classes")

    hit = 0
    total_pred = total_true = 0
    for image_path in images:
        detections = detector.detect(image_path)
        truth = read_truth(DATA / "test" / "labels" / (image_path.stem + ".txt"))
        predicted = Counter(d.label for d in detections)

        with Image.open(image_path) as source:
            width, height = source.size
        for d in detections:
            x1, y1, x2, y2 = d.box
            assert 0 <= x1 < x2 <= width, f"box outside image: {d.box} in {width}x{height}"
            assert 0 <= y1 < y2 <= height, f"box outside image: {d.box} in {width}x{height}"

        total_pred += len(detections)
        total_true += sum(truth.values())
        if detections:
            hit += 1

        shown = ", ".join(f"{k}:{v}" for k, v in predicted.most_common())
        print(f"{image_path.name[:46]:<46} {len(detections):>5} {sum(truth.values()):>5}  {shown}")

    print(f"\nimages with >=1 detection: {hit}/{len(images)}")
    print(f"boxes predicted: {total_pred}  ground truth: {total_true}")

    # Draw the first sample so the boxes can be eyeballed once.
    if images:
        with Image.open(images[0]) as source:
            canvas = source.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        colours = {"nodule": (125, 63, 152), "papule": (178, 58, 44),
                   "pustule": (191, 145, 38), "comedone": (74, 109, 140),
                   "acne": (178, 58, 44)}
        for d in detector.detect(images[0]):
            draw.rectangle(d.box, outline=colours.get(d.label, (255, 255, 255)), width=2)
        PREVIEW.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(PREVIEW, quality=88)
        print(f"preview: {PREVIEW}")


if __name__ == "__main__":
    main()
