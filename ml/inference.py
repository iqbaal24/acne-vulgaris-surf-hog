"""Inference entry point: classical SURF + HOG + SVM + heuristic lesion markers.

The classifier bundle in ml/weights/ is produced by ml_training/train_svm.py,
and lesion regions are marked using the classical CIELAB redness-blob detector
in ml/lesions.py (no deep learning / ONNX / YOLO).
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from django.conf import settings
from PIL import Image

from . import cam, features, lesions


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
    # One entry per detected lesion: {label, confidence, box}, boxes in upload
    # pixels.
    lesions: list = field(default_factory=list)
    # Per-type totals for the legend: [{label, name, count, color}].
    lesion_counts: list = field(default_factory=list)
    # Which model produced the boxes, so the UI can say so honestly.
    detector: str = "none"
    # Bytes of the annotated image (boxes drawn), or None to show the upload.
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


def _heuristic_lesions(image_path: str | Path) -> list[dict]:
    """Boxes from the classical CIELAB redness-blob detector."""
    try:
        with Image.open(image_path) as source:
            canvas = source.convert("RGB").resize(
                (lesions.DETECT_SIZE, lesions.DETECT_SIZE)
            )
            width, height = source.size
        rgb = np.asarray(canvas)
        regions = lesions.detect_lesions(rgb)
    except (OSError, ValueError):
        return []

    scale_x = width / lesions.DETECT_SIZE
    scale_y = height / lesions.DETECT_SIZE
    boxes = []
    for region in regions:
        radius = region["radius"]
        boxes.append(
            {
                "label": "acne",
                "confidence": round(min(1.0, region["score"] / 20.0), 3),
                "box": [
                    int(round((region["cx"] - radius) * scale_x)),
                    int(round((region["cy"] - radius) * scale_y)),
                    int(round((region["cx"] + radius) * scale_x)),
                    int(round((region["cy"] + radius) * scale_y)),
                ],
            }
        )
    return boxes


def detect_lesions(image_path: str | Path) -> tuple[list[dict], str]:
    """Boxes for one photo using the classical CIELAB redness detector."""
    return _heuristic_lesions(image_path), "heuristic"


# Below this share the acne branch used to be reported as "undetermined"
# instead of acne. Calibration on the held-out split says that refusal was
# unfounded: every test photo in [0.50, 0.60) was acne, and the binary head
# scores 93.44% at a plain 0.5 threshold. The label now follows the binary
# decision and the UI states the confidence, so a weak 0.51 reads as
# "terindikasi jerawat, keyakinan rendah" rather than as no answer.
UNDETERMINED_MARGIN = 0.50

# When the blob detector insists on this many candidate spots but the classifier
# still says normal, the two models are contradicting each other and the page
# should not print a confident "tidak berjerawat". Measured on the held-out
# split: 18 flags 2 of 44 normal photos (4.5%) while rescuing 4 of 17 acne
# photos (23.5%) from a wrong normal verdict. Lower thresholds flag far more
# normal photos than acne ones.
#
# Re-checked against the retuned detector in ml/lesions.py (which marks roughly
# three times as many candidates): across the stored upload corpus the normal
# photos top out at 5 boxes while the acne photos sit at a median of 14, so 18
# still clears the normal ceiling with room to spare. Revisit this number if the
# detector's scale changes again.
CONFLICT_BOXES = 18

# Conditional margin for naming a type once acne is confirmed: of the acne
# probability mass, the winning type must hold this share. Used only when the
# detector found no lesion to vote with.
TYPE_MARGIN = 0.55


def _binary_from(bundle, probabilities: dict, vector=None) -> tuple[str, float]:
    """Acne vs normal decision.

    A dedicated binary SVC (acne vs normal) is stored in the bundle when the
    training run produced one: on the held-out split it beats summing the two
    acne class probabilities (90.2% vs 88.5% accuracy, recall 64.7% vs 58.8% at
    100% precision). Without the head, the sum rule below is the fallback.
    """
    head = bundle.get("binary_model")
    if head is not None and vector is not None:
        proba = head.predict_proba(vector)[0]
        acne_p = float(proba[list(head.classes_).index(1)])
        threshold = float(bundle.get("binary_threshold", 0.5))
        if acne_p >= threshold:
            return "acne", acne_p
        return "non-acne", 1.0 - acne_p

    acne = probabilities.get("papule", 0.0) + probabilities.get("pustule", 0.0)
    if acne >= 0.5:
        return "acne", acne
    return "non-acne", probabilities.get("non-acne", 0.0)


def _name_type_from_counts(counts: list[dict]) -> str | None:
    """The lesion type the detector found most often, if it found any.

    Counting boxes is a stronger basis than one whole-image vote: every box was
    classified on its own pixels.
    """
    return counts[0]["label"] if counts else None


def _decide(proba_map: dict, binary_label: str, binary_confidence: float,
            counts: list[dict], mode: str) -> tuple[str, float, bool]:
    """Turn the SVM output into the label the UI shows.

    Returns (label, confidence, undetermined). The binary decision gates
    everything: it is the reliable one, and the three-class output only decides
    whether a type can be named.

    "Undetermined" is reserved for the three-class mode's acne branch. A
    normal-skin verdict at 55% is still a normal verdict, and the binary mode
    promises a straight acne / not-acne answer, so neither may be relabelled:
    doing so printed a verdict that contradicted its own confidence bar.
    """
    if binary_label == "non-acne":
        # Binary mode promises a straight acne / not-acne answer, so the
        # conflict rule only applies where the UI can explain itself.
        if mode == "three" and sum(row.get("count", 0) for row in counts or []) >= CONFLICT_BOXES:
            return "undetermined", binary_confidence, True
        return "non-acne", binary_confidence, False
    if mode == "binary":
        return "acne", binary_confidence, False
    if binary_confidence < UNDETERMINED_MARGIN:
        return "undetermined", binary_confidence, True

    # Acne is confirmed. Name a type only on per-lesion evidence: the type
    # comes from the boxes, because each box was classified on its own pixels.
    # With a detector installed and zero boxes, the only remaining basis would
    # be the whole-image classifier — the same model that cannot separate
    # papule from pustule (F1 0.67 on 8+9 test photos). Naming a type there
    # would print "Pustula 100%" over a photo with no marked lesion, which is
    # exactly the overclaim this project avoids.
    named = _name_type_from_counts(counts)
    if named is not None and named != "acne":
        return named, binary_confidence, False

    papule = proba_map.get("papule", 0.0)
    pustule = proba_map.get("pustule", 0.0)
    total = papule + pustule
    share = papule / total if total > 0 else 0.5
    if max(share, 1.0 - share) >= TYPE_MARGIN:
        return ("papule" if share > 0.5 else "pustule"), max(share, 1.0 - share), False
    return "acne", binary_confidence, False


def predict(image_path: str | Path, mode: str = "three") -> Prediction:
    """Classify one image.

    mode="three"  papule / pustule / non-acne, with "undetermined" when the top
                  two classes are too close to call
    mode="binary" acne / non-acne only
    """
    found, detector = detect_lesions(image_path)
    counts = cam.legend_entries(found)

    if not model_available():
        # No classifier bundle yet: still return the boxes, because the
        # detector is a separate model and may be installed on its own.
        return Prediction(
            lesions=found,
            lesion_counts=counts,
            detector=detector,
            annotated_image=(
                cam.render_result(image_path, found, "acne", 1.0) if found else None
            ),
        )

    bundle = load_bundle()
    interpolation = bundle["interpolation"]
    cell_size = bundle["cellsize"]
    threshold = bundle.get("threshold", 1000.0)

    extracted = features.extract(
        image_path,
        interpolation=interpolation,
        cell_size=cell_size,
        threshold=threshold,
        roi_keypoints=bundle.get("roi_keypoints", 1),
    )

    vector = bundle["scaler"].transform(extracted["features_full"].reshape(1, -1))
    model = bundle["model"]
    probabilities = model.predict_proba(vector)[0]
    classes = [int(c) for c in model.classes_]
    proba_map = {
        bundle["classes"][cls]: float(p) for cls, p in zip(classes, probabilities)
    }

    binary_label, binary_confidence = _binary_from(bundle, proba_map, vector)
    label, confidence, undetermined = _decide(
        proba_map, binary_label, binary_confidence, counts, mode
    )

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
        lesions=found,
        lesion_counts=counts,
        detector=detector,
        annotated_image=cam.render_result(image_path, found, label, confidence),
    )
