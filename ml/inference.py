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
    # Acne / not-acne decision, which the model separates far better than
    # papule vs pustule.
    binary_label: str = "non-acne"
    binary_confidence: float = 0.0
    # True when papule and pustule are too close to call.
    undetermined: bool = False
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


# Below this share of the top class, papule and pustule are reported as
# "undetermined" rather than forced into one of them. Measured on the held-out
# split: the two classes are not separable (confusion is symmetric), so a
# confident answer there would be a made-up one.
UNDETERMINED_MARGIN = 0.60


def _binary_from(bundle, probabilities: dict) -> tuple[str, float]:
    """Aggregate the three-class output into acne vs normal.

    The per-class SVM already separates normal from acne far better than it
    separates papule from pustule, so summing the two acne classes is a valid
    binary decision and needs no second model.
    """
    acne = probabilities.get("papule", 0.0) + probabilities.get("pustule", 0.0)
    if acne >= 0.5:
        return "acne", acne
    return "non-acne", probabilities.get("non-acne", 0.0)


def predict(image_path: str | Path, mode: str = "three") -> Prediction:
    """Classify one image.

    mode="three"  papule / pustule / non-acne, with "undetermined" when the top
                  two classes are too close to call
    mode="binary" acne / non-acne only
    """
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
    top_label = bundle["classes"][classes[index]]
    top_confidence = float(probabilities[index])

    proba_map = {
        bundle["classes"][cls]: float(p) for cls, p in zip(classes, probabilities)
    }

    label = top_label
    confidence = top_confidence
    undetermined = False
    binary_label, binary_confidence = _binary_from(bundle, proba_map)

    if mode == "binary":
        label = binary_label
        confidence = binary_confidence
    elif top_label in ("papule", "pustule") and top_confidence < UNDETERMINED_MARGIN:
        label = "undetermined"
        undetermined = True

    # A binary call at 52% is a coin flip dressed as a verdict. Same rule as the
    # three-class case: below the margin, say so instead of picking a side.
    if mode == "binary" and binary_confidence < UNDETERMINED_MARGIN:
        label = "undetermined"
        undetermined = True

    # Map the ROI from the working canvas back to the upload.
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
        confidence=confidence,
        probabilities=proba_map,
        roi=roi,
        keypoints=extracted["keypoints"],
        strongest=extracted["strongest"],
        binary_label=binary_label,
        binary_confidence=float(binary_confidence),
        undetermined=undetermined,
        annotated_image=annotate(image_path, roi, label, confidence),
    )


def annotate(image_path: str | Path, roi: list | None, label: str,
             confidence: float) -> io.BytesIO:
    """Stamp the verdict on the photo.

    No box is drawn. The classifier answers one question about the whole image
    ("is this acne, and which type"), and it does not localise individual
    lesions. The ROI box that used to be drawn here was the SURF anchor
    keypoint - the strongest Hessian blob in the frame - which on a face is
    usually a nostril edge, jaw shadow or hairline rather than a lesion. Drawing
    it made the app point at clear skin, so it is gone: a pointer that is wrong
    most of the time is worse than no pointer.
    """
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    draw = ImageDraw.Draw(image)
    accent = (120, 116, 108) if label == "undetermined" else (
        (176, 58, 58) if label != "non-acne" else (58, 108, 88)
    )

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
