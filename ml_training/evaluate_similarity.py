"""Feature stability: SURF and HOG similarity between the original image and
its CLAHE-transformed copy.

The journal evaluates stability this way because a feature set that changes
under a mild contrast transform cannot be trusted as a machine-learning input.
Similarity is the Pearson correlation between the two feature vectors.

Output: ml_training/results/similarity.json

Usage:
    python ml_training/evaluate_similarity.py --samples 300
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
FEATURES = BASE / "data" / "features"
RESULTS = BASE / "results"

sys.path.insert(0, str(ROOT))

from ml import features as F  # noqa: E402


def one(job: tuple[str, str, int]) -> dict:
    path, interpolation, cell = job
    image = F.open_rgb(ROOT / path)
    gray = F.load_gray(image, interpolation=interpolation)
    enhanced = F.apply_clahe(gray)

    original = F.extract(gray, interpolation=interpolation, cell_size=cell)
    transformed = F.extract(enhanced, interpolation=interpolation, cell_size=cell)

    return {
        "surf": F.similarity(original["surf"], transformed["surf"]),
        "hog": F.similarity(original["hog"], transformed["hog"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    best_path = RESULTS / "best.json"
    if best_path.is_file():
        best = json.loads(best_path.read_text(encoding="utf-8"))
        interpolation, cell = best["interpolation"], best["cellsize"]
    else:
        interpolation, cell = "lanczos3", 8

    rows = list(csv.DictReader(open(BASE / "data" / "manifest.csv")))
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(rows), size=min(args.samples, len(rows)), replace=False)
    jobs = [(rows[int(i)]["path"], interpolation, cell) for i in chosen]

    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(one, jobs, chunksize=8))

    surf = np.array([r["surf"] for r in results])
    hog = np.array([r["hog"] for r in results])

    payload = {
        "samples": len(results),
        "interpolation": interpolation,
        "cellsize": cell,
        "surf": {"mean": round(float(surf.mean()), 4),
                 "std": round(float(surf.std()), 4)},
        "hog": {"mean": round(float(hog.mean()), 4),
                "std": round(float(hog.std()), 4)},
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "similarity.json").write_text(json.dumps(payload, indent=2))
    print(f"SURF {payload['surf']['mean']:.4f}  HOG {payload['hog']['mean']:.4f} "
          f"({len(results)} citra)")


if __name__ == "__main__":
    main()
