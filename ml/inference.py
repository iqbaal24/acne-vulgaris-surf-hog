"""Inference entry point: SURF + HOG features -> SVM prediction.

The contract is the seam between the web app and the model:

    predict(image_path) -> Prediction(
        label, confidence, probabilities, roi, keypoints, annotated_image
    )

`roi` is [x1, y1, x2, y2] in pixel coordinates of the original upload, so the
view can draw it without knowing about the 128x128 working canvas.

The bundle in ml/weights/ is produced by ml_training/train_svm.py and carries
the scaler, the SVC, the winning configuration and the evaluation metrics.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from django.conf import settings
from PIL import Image, ImageDraw

from . import features, labels


@dataclass
class Prediction:
    label: str = "non-acne"
    confidence: float = 0.0
    probabilities: dict = field(default_factory=dict)
    roi: list | None = None
    keypoints: int = 0
    strongest: float = 0.0
    # Bytes of the annotated image (ROI box drawn), or None to show the upload.
    annotated_image: io.BytesIO | None = None


_bundle = None


def weights_path() -> Path:
    return Path(settings.ML_WEIGHTS_DIR) / settings.ML_WEIGHTS_FILENAME


def model_available() -> bool:
    return weights_path().is_file()


def load_bundle():
    """Load the joblib bundle once per process."""
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(weights_path())
    return _bundle


def reset_bundle() -> None:
    """Drop the cached bundle (used by tests and after retraining)."""
    global _bundle
    _bundle = None


def predict(image_path: str | Path) -> Prediction:
    if not model_available():
        # No bundle yet: keep the app usable instead of raising.
        return Prediction()

    bundle = load_bundle()
    interpolation = bundle["interpolation"]
    cell_size = bundle["cellsize"]
    threshold = bundle.get("threshold", 1000.0)

    # Pass the path straight through: extract() loads and preprocesses the image
    # once. Pre-loading here would resize a second time and shift the keypoints.
    extracted = features.extract(
        image_path,
        interpolation=interpolation,
        cell_size=cell_size,
        threshold=threshold,
    )

    # The served bundle is trained on the full block (SURF + HOG + colour).
    vector = bundle["scaler"].transform(extracted["features_full"].reshape(1, -1))
    model = bundle["model"]
    probabilities = model.predict_proba(vector)[0]
    classes = [int(c) for c in model.classes_]
    index = int(np.argmax(probabilities))
    label = bundle["classes"][classes[index]]

    # Map the ROI from the 128x128 working canvas back to the upload.
    roi = None
    with Image.open(image_path) as original:
        width, height = original.size
    if extracted["bbox"]:
        x1, y1, x2, y2 = extracted["bbox"]
        scale_x = width / features.WORK_SIZE
        scale_y = height / features.WORK_SIZE
        roi = [
            round(x1 * scale_x),
            round(y1 * scale_y),
            round(x2 * scale_x),
            round(y2 * scale_y),
        ]

    return Prediction(
        label=label,
        confidence=float(probabilities[index]),
        probabilities={
            bundle["classes"][cls]: float(p)
            for cls, p in zip(classes, probabilities)
        },
        roi=roi,
        keypoints=extracted["keypoints"],
        strongest=extracted["strongest"],
        annotated_image=annotate(image_path, roi, label, float(probabilities[index])),
    )


def annotate(image_path: str | Path, roi: list | None, label: str,
             confidence: float) -> io.BytesIO:
    """Draw the ROI box and the predicted class on the uploaded photo."""
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    draw = ImageDraw.Draw(image)
    accent = (176, 58, 58) if label != "non-acne" else (58, 108, 88)

    if roi:
        x1, y1, x2, y2 = roi
        draw.rectangle([x1, y1, x2, y2], outline=accent, width=3)

    caption = f"{labels.display_name(label)} {confidence * 100:.0f}%"
    padding = max(6, int(min(image.size) * 0.012))
    text_width = draw.textlength(caption)
    draw.rectangle(
        [8, 8, 8 + text_width + padding * 2, 8 + 14 + padding * 2],
        fill=accent,
    )
    draw.text((8 + padding, 8 + padding), caption, fill=(255, 255, 255))

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    return buffer
