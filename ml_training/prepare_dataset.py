"""Build the 1,500-image dataset used by the journal's experiment.

    class 0  non-acne / normal skin   500
    class 1  papule                   500
    class 2  pustule                  500
    80% train (1,200) / 20% test (300), stratified, fixed seed

Sources (already extracted under ml_training/data/raw/):
    papule, pustule   Kaggle "Acne dataset" (archive.zip in the repo root)
    normal_skin       Kaggle "Skin Disease Detection Dataset", Normal Skin class

The normal-skin source ships 4 augmented crops per original photograph, so the
files are deduplicated by base name before sampling; otherwise the same face
would land in both train and test.

Output: ml_training/data/manifest.csv with columns path,label,split.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
MANIFEST = BASE / "data" / "manifest.csv"

CLASSES = {0: "non-acne", 1: "papule", 2: "pustule"}
SOURCES = {
    0: RAW / "normal_skin" / "train",
    1: RAW / "papule" / "train",
    2: RAW / "pustule" / "train",
}
PER_CLASS = 500
TRAIN_RATIO = 0.8
SEED = 42

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# normal_-46-_jpg.rf.<hash>_0_8557.jpeg -> normal_-46-_jpg.rf.<hash>
_AUGMENT_SUFFIX = re.compile(r"_\d+_\d+$")


def dedupe_by_origin(paths: list[Path]) -> list[Path]:
    """Keep one file per original photograph."""
    seen: dict[str, Path] = {}
    for path in sorted(paths):
        key = _AUGMENT_SUFFIX.sub("", path.stem)
        seen.setdefault(key, path)
    return list(seen.values())


def collect(folder: Path) -> list[Path]:
    paths = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
    return dedupe_by_origin(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=PER_CLASS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows: list[dict] = []

    for label, folder in SOURCES.items():
        if not folder.is_dir():
            raise SystemExit(f"Missing source folder: {folder}")
        paths = collect(folder)
        if len(paths) < args.per_class:
            raise SystemExit(
                f"{CLASSES[label]}: only {len(paths)} unique images, "
                f"need {args.per_class}"
            )
        rng.shuffle(paths)
        chosen = sorted(paths[: args.per_class])

        train_count = int(round(len(chosen) * TRAIN_RATIO))
        for index, path in enumerate(chosen):
            rows.append(
                {
                    "path": str(path.relative_to(BASE.parent)),
                    "label": label,
                    "split": "train" if index < train_count else "test",
                }
            )
        print(f"{CLASSES[label]:9s} {len(chosen):4d} images "
              f"({train_count} train / {len(chosen) - train_count} test)")

    rng.shuffle(rows)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {MANIFEST}")


if __name__ == "__main__":
    main()
