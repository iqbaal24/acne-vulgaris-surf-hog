#!/usr/bin/env python3
"""Deploy this project to a Hugging Face Space (Docker SDK).

NOTE: since 2026 Hugging Face requires a PRO subscription to host Docker or
Gradio Spaces on the free cpu-basic tier; a free account is rejected with
`402 Payment Required` at repo creation. Static Spaces remain free, but they
cannot run Django. Use `render.yaml` for a no-card deploy; this script is for
accounts that do have PRO.

Usage:
    .venv/bin/hf auth login         # write token, cached locally
    python deploy/hf_space.py       # creates <username>/acne-vulgaris
    python deploy/hf_space.py --repo <username>/<name>

The script copies only what the web app needs at runtime (it skips the 127 MB
dataset archive, training data and local virtualenvs), uploads everything in a
single commit, and sets the production environment variables/secrets in the
Space. Large model files are uploaded through the Hub's Xet/LFS path, so a
plain `git push` is not required.
"""

from __future__ import annotations

import argparse
import os
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Everything the running container reads. Anything not listed here is training
# material and stays out of the Space.
INCLUDE_DIRS = ["config", "detector", "ml", "templates", "static"]
INCLUDE_FILES = [
    "manage.py",
    "requirements.txt",
    "Dockerfile",
    "entrypoint.sh",
    ".dockerignore",
]
# The "Penelitian" page reads these JSON metrics at request time.
INCLUDE_EXTRA = ["ml_training/results"]


def copy_tree(src: Path, dst: Path) -> None:
    """Copy a directory without the caches and bytecode a dev machine collects."""
    ignore = shutil.ignore_patterns(
        "__pycache__", "*.pyc", ".DS_Store", "*.ipynb_checkpoints"
    )
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)


def build_staging(stage: Path) -> None:
    for name in INCLUDE_DIRS + INCLUDE_EXTRA:
        source = ROOT / name
        if not source.exists():
            sys.exit(f"missing required path: {source}")
        copy_tree(source, stage / name)
    for name in INCLUDE_FILES:
        source = ROOT / name
        if not source.exists():
            sys.exit(f"missing required file: {source}")
        shutil.copy2(source, stage / name)
    shutil.copy2(ROOT / "deploy" / "hf" / "README.md", stage / "README.md")

    weights = stage / "ml" / "weights"
    missing = [p.name for p in weights.glob("*") if p.suffix in {".onnx", ".joblib"}]
    if not missing:
        sys.exit(f"no model weights found in {weights}; inference would be disabled")
    size_mb = sum(p.stat().st_size for p in weights.iterdir() if p.is_file()) / 1e6
    print(f"weights: {len(missing)} files, {size_mb:.0f} MB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", help="<username>/<space-name> (default: acne-vulgaris)")
    parser.add_argument("--name", default="acne-vulgaris", help="Space name")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build the upload tree and stop before touching the Hub",
    )
    parser.add_argument(
        "--stage-dir",
        help="where --dry-run writes the tree (default: a temp dir, printed)",
    )
    args = parser.parse_args()

    if args.dry_run:
        stage = Path(args.stage_dir).resolve() if args.stage_dir else Path(
            tempfile.mkdtemp(prefix="hf-space-", dir=os.environ.get("TMPDIR"))
        )
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        build_staging(stage)
        total = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
        print(f"staged {sum(1 for p in stage.rglob('*') if p.is_file())} files, {total / 1e6:.0f} MB -> {stage}")
        return 0

    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError, LocalTokenNotFoundError
    except ImportError:
        sys.exit(
            "huggingface_hub is not installed. Run:\n"
            '    pip install "huggingface_hub>=0.27"'
        )

    token = os.environ.get("HF_TOKEN")
    # With HF_TOKEN unset, HfApi falls back to the token `hf auth login` cached
    # in ~/.cache/huggingface, so a local login is enough to deploy.
    api = HfApi(token=token)
    try:
        username = api.whoami()["name"]
    except (HfHubHTTPError, LocalTokenNotFoundError) as exc:
        sys.exit(
            "Hugging Face menolak kredensialnya / belum login.\n"
            "Jalankan sekali di terminal:\n"
            "    .venv/bin/hf auth login\n"
            "atau ekspor token write dari https://huggingface.co/settings/tokens :\n"
            "    export HF_TOKEN=hf_xxx\n"
            f"detail: {exc}"
        )

    repo_id = args.repo or f"{username}/{args.name}"
    print(f"target Space: https://huggingface.co/spaces/{repo_id}")

    stage = Path(tempfile.mkdtemp(prefix="hf-space-", dir=os.environ.get("TMPDIR")))
    try:
        build_staging(stage)

        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="docker",
            private=False,
            exist_ok=True,
        )

        print("uploading (first push takes a couple of minutes)...")
        api.upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=str(stage),
            commit_message="Deploy acne-vulgaris (Django + ONNX) to HF Spaces",
            # Full sync: files deleted locally disappear from the Space too.
            delete_patterns=["*"],
        )

        # Production environment. DEBUG off, and the secret is generated here so
        # it never lands in git. Allowing the wildcard host is enough because
        # the platform domain is <owner>-<space>.hf.space.
        api.add_space_variable(repo_id, "DJANGO_DEBUG", "False")
        api.add_space_variable(repo_id, "DJANGO_ALLOWED_HOSTS", ".hf.space,localhost,127.0.0.1")
        api.add_space_variable(
            repo_id,
            "DJANGO_CSRF_TRUSTED_ORIGINS",
            "https://*.hf.space",
        )
        api.add_space_secret(repo_id, "DJANGO_SECRET_KEY", secrets.token_urlsafe(50))
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    print(
        "\ndone. First build takes ~3-5 minutes (pip install + 75 MB of weights).\n"
        f"watch the build log: https://huggingface.co/spaces/{repo_id}\n"
        f"app URL:            https://{repo_id.replace('/', '-').replace('_', '-').lower()}.hf.space"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())