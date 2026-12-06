"""Resolve the dataset config for whichever machine is running.

`data/acne04.yaml` is tracked with relative image paths and no `path` key, so the
same file works on a laptop and on Colab. Ultralytics needs an absolute `path`,
so this module writes a resolved copy next to the data directory and returns it.

    from dataset_config import dataset_yaml
    data = dataset_yaml()          # -> Path to the generated yaml
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "data" / "acne04.yaml"
DEFAULT_DATA = ROOT / "data" / "yolo-acne04"

# Where the resolved config is written. Kept inside data/ so it is git-ignored
# along with the dataset itself.
RESOLVED = ROOT / "data" / "acne04.resolved.yaml"


def data_dir() -> Path:
    """Dataset root: $ACNE04_DATA if set, else the in-repo download."""
    return Path(os.environ.get("ACNE04_DATA", DEFAULT_DATA)).expanduser().resolve()


def dataset_yaml(force: bool = False) -> Path:
    """Write and return a yaml with an absolute `path` pointing at the images."""
    root = data_dir()
    if not (root / "train" / "images").is_dir():
        raise SystemExit(
            f"dataset not found at {root}\n"
            "download it first:\n"
            "  kaggle datasets download -d walkervs/acne04-detection-v5i-yolov11 "
            f"--unzip -p {root}"
        )

    body = TEMPLATE.read_text() if TEMPLATE.is_file() else None
    if body is None:
        raise SystemExit(
            f"dataset config template missing: {TEMPLATE}\n"
            "it is tracked in git, so this means the checkout is incomplete:\n"
            "  git checkout -- ml_training/data/acne04.yaml"
        )
    if not force and RESOLVED.is_file():
        # Regenerate when the data moved (different machine, different mount).
        current = RESOLVED.read_text()
        if f"path: {root}" in current:
            return RESOLVED

    RESOLVED.write_text(f"path: {root}\n{body}")
    return RESOLVED


if __name__ == "__main__":
    print(dataset_yaml())
