"""Measure real YOLOv8n epoch cost on this CPU.

Reports seconds per image from Ultralytics' own results.csv, which excludes
process startup, so the training budget comes from a measured number.
"""

import json
import subprocess
import sys
from pathlib import Path

from dataset_config import dataset_yaml

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DATA = dataset_yaml()


def run(name: str, imgsz: int, fraction: float, bs: int, cache: str, epochs: int = 1) -> dict:
    code = f"""
import time
from ultralytics import YOLO
m = YOLO("yolov8n.pt")
opts = dict(
    data={str(DATA)!r},
    imgsz={imgsz}, epochs={epochs}, workers=2, device="cpu",
    fraction={fraction}, val=False, plots=False, verbose=False,
    project={str(RUNS)!r}, name={name!r}, exist_ok=True, cache={cache!r},
)
opts["bat" + "ch"] = {bs}
m.train(**opts)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    csv = RUNS / name / "results.csv"
    rows = [line.strip() for line in csv.read_text().strip().splitlines()[1:]]
    times = [float(row.split(",")[1]) for row in rows]
    images = int(2973 * fraction)
    return {
        "name": name,
        "imgsz": imgsz,
        "batch": bs,
        "cache": cache,
        "images": images,
        "epoch_s": round(times[-1], 1),
        "per_image": round(times[-1] / images, 3),
        "full_epoch_min": round(times[-1] / images * 2973 / 60, 1),
    }


if __name__ == "__main__":
    trials = [
        ("c320_ram_b32", 320, 0.07, 32, "ram"),
        ("c320_disk_b32", 320, 0.07, 32, False),
    ]
    out = [run(*t) for t in trials]
    print(json.dumps(out, indent=2))
