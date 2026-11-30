"""Build the dataset, using augmentation properly.

    class 0  non-acne / normal skin
    class 1  papule
    class 2  pustule

Split rule (the part that decides whether any score is real):

    test  -> ONE file per source photo, and that photo never appears in training
    train -> EVERY augmentation variant of the training photos

Earlier versions kept one file per photo in both splits. That was right for the
test set and wasteful for training: the Kaggle acne folders ship 533 papule and
438 pustule files derived from 32 and 35 *training* photos, and those variants
are legitimate training data. Augmentation may multiply the training set; it
must never cross into the test set.

Why grouping matters at all: the sources are augmentation farms. Their 1,032 and
1,006 files come from 44 and 45 distinct photographs (up to 84 variants each),
and the dataset's own train/test/valid folders reuse the same photo across
splits. Splitting by file puts the same photograph in train and test and
inflates every score.

Outputs:
    ml_training/data/manifest.csv         train rows (all variants)
    ml_training/data/manifest_test.csv    test rows (one file per photo)
    ml_training/data/dataset_stats.json   counts per class and split
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import random
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
TRAIN_CSV = BASE / "data" / "manifest.csv"
TEST_CSV = BASE / "data" / "manifest_test.csv"
STATS = BASE / "data" / "dataset_stats.json"

CLASSES = {0: "non-acne", 1: "papule", 2: "pustule"}
SOURCES = {
    0: RAW / "normal_skin" / "train",
    1: RAW / "papule" / "train",
    2: RAW / "pustule" / "train",
}
TEST_RATIO = 0.2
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
    groups: dict[str, list[Path]] = collections.defaultdict(list)
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() in IMAGE_SUFFIXES:
            groups[origin_key(path)].append(path)
    return dict(groups)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-ratio", type=float, default=TEST_RATIO)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    train_rows: list[dict] = []
    test_rows: list[dict] = []
    stats: dict = {
        "seed": args.seed,
        "test_ratio": args.test_ratio,
        "rule": "test = 1 file per photo; train = every augmentation variant",
        "classes": {},
    }

    for label, folder in SOURCES.items():
        if not folder.is_dir():
            raise SystemExit(f"Missing source folder: {folder}")

        groups = collect(folder)
        origins = sorted(groups)
        rng.shuffle(origins)

        test_count = int(round(len(origins) * args.test_ratio))
        test_origins = set(origins[:test_count])

        for origin in origins:
            files = sorted(groups[origin])
            if origin in test_origins:
                test_rows.append({
                    "path": str(files[0].relative_to(BASE.parent)),
                    "label": label,
                    "split": "test",
                    "origin": origin,
                })
            else:
                for path in files:
                    train_rows.append({
                        "path": str(path.relative_to(BASE.parent)),
                        "label": label,
                        "split": "train",
                        "origin": origin,
                    })

        entry = {
            "origins": len(origins),
            "max_variants_per_origin": max(len(v) for v in groups.values()),
            "train_origins": len(origins) - len(test_origins),
            "test_origins": len(test_origins),
            "train_files": sum(len(groups[o]) for o in origins
                               if o not in test_origins),
            "test_files": len(test_origins),
        }
        stats["classes"][CLASSES[label]] = entry
        print(f"{CLASSES[label]:9s} {len(origins):4d} foto (maks "
              f"{entry['max_variants_per_origin']:2d} varian) -> "
              f"{entry['train_origins']:4d} latih ({entry['train_files']:5d} berkas) | "
              f"{entry['test_origins']:3d} uji")

    # Leakage guard: no origin may appear in both splits.
    leaked = {r["origin"] for r in train_rows} & {r["origin"] for r in test_rows}
    if leaked:
        raise SystemExit(f"Leakage: {len(leaked)} origins in both splits")
    stats["leakage_check"] = "0 origins shared between train and test"

    rng.shuffle(train_rows)
    TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in ((TRAIN_CSV, train_rows), (TEST_CSV, test_rows)):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["path", "label", "split", "origin"]
            )
            writer.writeheader()
            writer.writerows(rows)

    STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"\nlatih {len(train_rows):5d} berkas -> {TRAIN_CSV}")
    print(f"uji   {len(test_rows):5d} berkas -> {TEST_CSV}")
    print(f"statistik -> {STATS}")


if __name__ == "__main__":
    main()
