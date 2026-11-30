"""Build the dataset used by the journal's experiment, grouped by source photo.

    class 0  non-acne / normal skin
    class 1  papule
    class 2  pustule
    train/test split 80/20, grouped by ORIGINAL PHOTO, fixed seed

Why grouping matters: the Kaggle "Acne dataset" entries for papule and pustule
are augmentation farms. Their 1,032 and 1,006 files come from 44 and 45 distinct
photographs (up to 84 variants each), and the dataset's own train/test/valid
folders reuse the same photo across splits. Splitting by file therefore puts the
same photograph in train and test and inflates every score.

This script therefore:
    1. strips every augmentation suffix the sources use, repeatedly, until the
       name stops changing;
    2. keeps ONE representative file per source photo;
    3. splits whole photo groups, never individual files.

With the sources in this repo that yields ~44 papule and ~45 pustule photos, so
the split is 7 test photos per acne class. That is small, and the reported
metrics have to be read with it in mind - which is the honest output.

Output: ml_training/data/manifest.csv with columns path,label,split,origin
        plus ml_training/data/dataset_stats.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
MANIFEST = BASE / "data" / "manifest.csv"
STATS = BASE / "data" / "dataset_stats.json"

CLASSES = {0: "non-acne", 1: "papule", 2: "pustule"}
SOURCES = {
    0: RAW / "normal_skin" / "train",
    1: RAW / "papule" / "train",
    2: RAW / "pustule" / "train",
}
TRAIN_RATIO = 0.8
SEED = 42

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# Every augmentation scheme the sources use:
#   normal_-46-_jpg.rf.<hash>_0_8557.jpeg   Roboflow hash + resize farm suffix
#   Papule10_JPG_jpg.rf.<hash>.jpg          Roboflow hash only
#   anything_aug3.jpg                       generic augment tag
_AUGMENT_PATTERNS = (
    re.compile(r"\.rf\.[0-9a-f]{8,}$", re.IGNORECASE),
    re.compile(r"_\d+_\d+$"),
    re.compile(r"(?:_aug|_rot|_flip|_crop|_bright)\d*$", re.IGNORECASE),
)


def origin_key(path: Path) -> str:
    """Derive the source-photo identifier by peeling suffixes until stable."""
    stem = path.stem
    while True:
        stripped = stem
        for pattern in _AUGMENT_PATTERNS:
            stripped = pattern.sub("", stripped)
        if stripped == stem:
            return stem
        stem = stripped


def collect(folder: Path) -> dict[str, list[Path]]:
    """Group files by source photo: origin -> [files]."""
    groups: dict[str, list[Path]] = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            groups.setdefault(origin_key(path), []).append(path)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows: list[dict] = []
    stats: dict = {"seed": args.seed, "train_ratio": args.train_ratio, "classes": {}}

    for label, folder in SOURCES.items():
        if not folder.is_dir():
            raise SystemExit(f"Missing source folder: {folder}")

        groups = collect(folder)
        origins = sorted(groups)
        rng.shuffle(origins)

        train_count = int(round(len(origins) * args.train_ratio))
        train_origins = set(origins[:train_count])

        files_per_origin = [len(groups[o]) for o in origins]
        for origin in origins:
            # One representative file per photo: the first in sorted order keeps
            # the choice deterministic and independent of the shuffle.
            path = sorted(groups[origin])[0]
            rows.append(
                {
                    "path": str(path.relative_to(BASE.parent)),
                    "label": label,
                    "split": "train" if origin in train_origins else "test",
                    "origin": origin,
                }
            )

        stats["classes"][CLASSES[label]] = {
            "files": sum(files_per_origin),
            "origins": len(origins),
            "max_variants_per_origin": max(files_per_origin),
            "train_origins": len(train_origins),
            "test_origins": len(origins) - len(train_origins),
        }
        print(
            f"{CLASSES[label]:9s} {sum(files_per_origin):5d} file -> "
            f"{len(origins):4d} foto asli (maks {max(files_per_origin):3d} varian) "
            f"| {len(train_origins)} latih / {len(origins) - len(train_origins)} uji"
        )

    # Leakage guard: no origin may appear in both splits.
    train_origins = {r["origin"] for r in rows if r["split"] == "train"}
    test_origins = {r["origin"] for r in rows if r["split"] == "test"}
    leaked = train_origins & test_origins
    if leaked:
        raise SystemExit(f"Leakage: {len(leaked)} origins in both splits")
    stats["leakage_check"] = "0 origins shared between train and test"

    rng.shuffle(rows)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["path", "label", "split", "origin"]
        )
        writer.writeheader()
        writer.writerows(rows)

    STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"\n{len(rows)} foto asli -> {MANIFEST}")
    print(f"statistik -> {STATS}")


if __name__ == "__main__":
    main()
