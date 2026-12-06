"""End-to-end check: upload a real acne photo through the Django app.

Uses the test client so the whole path runs — form validation, storage,
`predict()`, the annotated image, the result page — and prints what the user
would actually see. Guards against a model that loads but whose boxes never
reach the template.

    .venv/bin/python ml_training/smoke_app.py
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")

import django  # noqa: E402

django.setup()

from django.test import Client  # noqa: E402
from django.urls import reverse  # noqa: E402

from detector.models import Detection  # noqa: E402
from dataset_config import data_dir  # noqa: E402

DATA = data_dir() / "test" / "images"


def main() -> None:
    samples = sorted(DATA.glob("*.jpg"))[:3]
    if not samples:
        raise SystemExit("no test images; download the dataset first")

    client = Client()
    for sample in samples:
        payload = io.BytesIO(sample.read_bytes())
        payload.name = sample.name
        response = client.post(reverse("detector:index"), {"image": payload, "mode": "three"})
        if response.status_code != 302:
            print(f"{sample.name}: upload rejected ({response.status_code})")
            continue

        detection = Detection.objects.latest("created_at")
        page = client.get(reverse("detector:result", args=[detection.pk]))
        body = page.content.decode()

        print(f"\n{sample.name}")
        print(f"  label            : {detection.label} ({detection.confidence:.0%})")
        print(f"  binary           : {detection.binary_label} "
              f"({detection.binary_confidence:.0%})")
        print(f"  boxes by         : {detection.detector}")
        print(f"  lesions          : {detection.lesion_total}")
        for row in detection.lesion_counts:
            print(f"    {row['name']:<14} {row['count']}")
        print(f"  result image     : {bool(detection.result_image)}")
        print(f"  page status      : {page.status_code}")
        print(f"  renders 'Lesi per jenis': {'Lesi per jenis' in body}")
        print(f"  inference        : {detection.inference_ms} ms")


if __name__ == "__main__":
    main()
