"""Extract SURF, HOG and colour features for every image in the manifest.

One pass per image and interpolation computes the SURF descriptor once and the
four HOG variants (cellsize 4, 8, 16, 32), because keypoint detection dominates
the cost and does not depend on the cellsize.

Outputs (ml_training/data/features/):
    surf_<interp>.npz              X_surf, X_colour, bbox, keypoints, strongest
    hog_<interp>_<cell>.npz        X_hog
    labels.npz                     y, split

Usage:
    python ml_training/build_features.py
    python ml_training/build_features.py --workers 6 --interpolations lanczos3
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
DATA = BASE / "data"
FEATURES = DATA / "features"
TRAIN_MANIFEST = DATA / "manifest.csv"
TEST_MANIFEST = DATA / "manifest_test.csv"

sys.path.insert(0, str(ROOT))

from ml import features as F  # noqa: E402  (needs ROOT on sys.path)

INTERPOLATIONS = ("bicubic", "bilinear", "lanczos3")
CELL_SIZES = F.CELL_SIZES
THRESHOLD = F.DEFAULT_THRESHOLD


def read_manifest() -> list[dict]:
    """Training rows (all augmentation variants) plus test rows (one per photo)."""
    rows: list[dict] = []
    for path in (TRAIN_MANIFEST, TEST_MANIFEST):
        if not path.is_file():
            raise SystemExit(f"Missing manifest: {path} - run prepare_dataset.py")
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def process(job: tuple[str, str, int]) -> dict:
    """Compute SURF, colour and every HOG variant for one image."""
    path, interpolation, roi_keypoints = job
    result = F.extract(ROOT / path, interpolation=interpolation, cell_size=CELL_SIZES[0],
                       threshold=THRESHOLD, roi_keypoints=roi_keypoints)
    hogs = {CELL_SIZES[0]: result["hog"]}
    patches = result.get("patches") or []
    for cell in CELL_SIZES[1:]:
        # Same ROIs as the served cell size; only the HOG grid changes.
        if not patches:
            hogs[cell] = np.zeros(F.hog_dimension(cell))
            continue
        hogs[cell] = np.mean([F.hog_vector(p, cell) for p in patches], axis=0)
    return {
        "surf": result["surf"],
        "colour": result["colour"],
        "bbox": result["bbox"],
        "keypoints": result["keypoints"],
        "strongest": result["strongest"],
        "hog": hogs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--interpolations", nargs="*", default=list(INTERPOLATIONS))
    parser.add_argument(
        "--roi-keypoints", type=int, default=1,
        help="Keypoints averaged into one ROI feature block (1 = journal's "
             "single anchor). Caches are suffixed _k<N> when N > 1.",
    )
    args = parser.parse_args()

    rows = read_manifest()
    FEATURES.mkdir(parents=True, exist_ok=True)
    k = max(1, args.roi_keypoints)
    suffix = "" if k == 1 else f"_k{k}"

    y = np.array([int(r["label"]) for r in rows])
    split = np.array([r["split"] for r in rows])
    np.savez_compressed(FEATURES / "labels.npz", y=y, split=split)

    for interpolation in args.interpolations:
        started = time.perf_counter()
        jobs = [(r["path"], interpolation, k) for r in rows]
        results: list[dict] = []

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for index, result in enumerate(pool.map(process, jobs, chunksize=8), 1):
                results.append(result)
                if index % 300 == 0:
                    elapsed = time.perf_counter() - started
                    rate = index / elapsed
                    print(f"  [{interpolation}] {index}/{len(jobs)} "
                          f"{rate:.1f} img/s eta {(len(jobs) - index) / rate:.0f}s",
                          flush=True)

        np.savez_compressed(
            FEATURES / f"surf_{interpolation}{suffix}.npz",
            X_surf=np.vstack([r["surf"] for r in results]),
            X_colour=np.vstack([r["colour"] for r in results]),
            keypoints=np.array([r["keypoints"] for r in results]),
            strongest=np.array([r["strongest"] for r in results]),
            bbox=np.array([r["bbox"] if r["bbox"] else (-1, -1, -1, -1)
                           for r in results]),
        )

        for cell in CELL_SIZES:
            np.savez_compressed(
                FEATURES / f"hog_{interpolation}_{cell}{suffix}.npz",
                X_hog=np.vstack([r["hog"][cell] for r in results]),
            )

        keypoints = np.array([r["keypoints"] for r in results])
        print(f"{interpolation}: {len(results)} images in "
              f"{time.perf_counter() - started:.0f}s "
              f"(mean keypoints {keypoints.mean():.0f}, "
              f"above threshold {np.mean(keypoints > 0) * 100:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
