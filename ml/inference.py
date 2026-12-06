"""Inference entry point: lesion detection (YOLO) + whole-image classification.

Two models answer two different questions, and the app needs both:

* **YOLO** (`ml/yolo.py`) finds each lesion, draws its box and names its type.
  This is what puts rectangles on the photo and where the per-type counts come
  from.
* **The classifier bundle** (SURF+HOG or MobileNetV2 + SVM) answers the
  whole-image question "is this acne at all", which it separates far better than
  it separates papule from pustule.

The contract is the seam between the web app and the models:

    predict(image_path) -> Prediction(
        label, confidence, probabilities, lesions, lesion_counts,
        roi, keypoints, annotated_image
    )

Boxes in `lesions` are [x1, y1, x2, y2] in pixel coordinates of the original
upload, so the view can draw them without knowing about letterboxing.

The bundle in ml/weights/ is produced by ml_training/train_cnn.py; the detector by
ml_training/train_yolo.py.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from django.conf import settings
from PIL import Image

from . import cam, features, lesions, yolo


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


_detector = None


def detector_available() -> bool:
    return Path(settings.ML_YOLO_MODEL).is_file()


def load_detector() -> yolo.YoloDetector:
    """Load the ONNX detector once per process."""
    global _detector
    if _detector is None:
        _detector = yolo.YoloDetector.from_path(Path(settings.ML_YOLO_MODEL))
    return _detector


def reset_detector() -> None:
    global _detector
    _detector = None


_cam_model = None


def cam_available() -> bool:
    return weights_path().is_file() and settings.ML_CAM_CONV_MODEL.is_file()


def load_cam():
    """Load the CAM model once per process.

    The served bundle is preferred: its own linear weights explain the exact
    decision the user sees. The separate probe is the fallback for a non-linear
    served model.
    """
    global _cam_model
    if _cam_model is None:
        _cam_model = cam.CamModel(
            weights_path(),
            settings.ML_CAM_CONV_MODEL,
            fallback_bundle=settings.ML_CAM_BUNDLE,
        )
    return _cam_model


def reset_cam() -> None:
    global _cam_model
    _cam_model = None


def _heuristic_lesions(image_path: str | Path) -> list[dict]:
    """Fallback boxes from the redness-blob detector, for when YOLO is absent.

    The blob detector has no notion of lesion type, so every box it produces is
    labelled `acne` — a detected lesion whose kind is unknown. It exists so the
    app still marks something before a trained detector is installed.
    """
    try:
        with Image.open(image_path) as source:
            canvas = source.convert("RGB").resize(
                (lesions.DETECT_SIZE, lesions.DETECT_SIZE)
            )
            width, height = source.size
        rgb = np.asarray(canvas)

        cam_map = None
        if cam_available():
            try:
                cam_map = load_cam().cam_map(
                    cam.preprocess_for_cnn(canvas), lesions.DETECT_SIZE, "acne"
                )
            except (OSError, ValueError, KeyError):
                cam_map = None

        regions = lesions.detect_lesions(rgb, cam=cam_map)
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
    """Boxes and types for one photo, plus the name of the model that made them.

    A trained detector returning nothing is treated as a real answer ("no lesion
    above the confidence threshold"), not as a reason to fall back: the
    heuristic fires on any red spot, including scars and shadows, so swapping it
    in silently would undo the point of training the detector.
    """
    if detector_available():
        try:
            found = load_detector().detect(image_path)
        except (OSError, ValueError, RuntimeError):
            found = None
        if found is not None:
            return (
                [
                    {"label": d.label, "confidence": d.confidence, "box": d.box}
                    for d in found
                ],
                "yolo",
            )

    return _heuristic_lesions(image_path), "heuristic"


# Below this share of the top class, papule and pustule are reported as
# "undetermined" rather than forced into one of them. Measured on the held-out
# split: the two classes are not separable (confusion is symmetric), so a
# confident answer there would be a made-up one.
UNDETERMINED_MARGIN = 0.60

# Conditional margin for naming a type once acne is confirmed: of the acne
# probability mass, the winning type must hold this share. Used only when the
# detector found no lesion to vote with.
TYPE_MARGIN = 0.55


def _predict_cnn(bundle, image_path) -> tuple[np.ndarray, dict]:
    """Probabilities from the MobileNetV2 bundle (the higher-accuracy backend).

    The embedding is produced by the same ONNX session the CAM overlay uses, so
    the two never disagree about preprocessing.
    """
    model_cam = load_cam()
    with Image.open(image_path) as source:
        canvas = source.convert("RGB").resize((224, 224))
    tensor = cam.preprocess_for_cnn(canvas)
    fmap = model_cam.feature_map(tensor)
    pooled = fmap.mean(axis=(1, 2))

    vector = bundle["scaler"].transform(pooled[None])
    probabilities = bundle["model"].predict_proba(vector)[0]
    classes = [int(c) for c in bundle["model"].classes_]
    return probabilities, {
        bundle["classes"][cls]: float(p) for cls, p in zip(classes, probabilities)
    }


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


def _name_type_from_counts(counts: list[dict]) -> str | None:
    """The lesion type the detector found most often, if it found any.

    Counting boxes is a stronger basis than one whole-image vote: every box was
    classified on its own pixels.
    """
    return counts[0]["label"] if counts else None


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
    backend = bundle.get("feature_set", "surf_hog")

    if backend == "cnn":
        probabilities, proba_map = _predict_cnn(bundle, image_path)
        # SURF statistics are still reported on the result page, so run the
        # feature extraction even when the decision comes from the CNN.
        extracted = features.extract(image_path)
    else:
        interpolation = bundle["interpolation"]
        cell_size = bundle["cellsize"]
        threshold = bundle.get("threshold", 1000.0)

        # Pass the path straight through: extract() loads and preprocesses the
        # image once. Pre-loading here would resize a second time and shift the
        # keypoints.
        extracted = features.extract(
            image_path,
            interpolation=interpolation,
            cell_size=cell_size,
            threshold=threshold,
        )

        # The SURF/HOG bundle is trained on the full block (+ colour).
        vector = bundle["scaler"].transform(extracted["features_full"].reshape(1, -1))
        model = bundle["model"]
        probabilities = model.predict_proba(vector)[0]
        classes = [int(c) for c in model.classes_]
        proba_map = {
            bundle["classes"][cls]: float(p) for cls, p in zip(classes, probabilities)
        }

    classes = [int(c) for c in bundle["model"].classes_]
    index = int(np.argmax(probabilities))
    top_label = bundle["classes"][classes[index]]
    top_confidence = float(probabilities[index])

    label = top_label
    confidence = top_confidence
    undetermined = False
    binary_label, binary_confidence = _binary_from(bundle, proba_map)

    # The binary decision gates everything: it is the reliable one. The
    # three-class output only decides whether a type can be named.
    if binary_confidence < UNDETERMINED_MARGIN:
        label = "undetermined"
        confidence = binary_confidence
        undetermined = True
    elif binary_label == "non-acne":
        label = "non-acne"
        confidence = binary_confidence
    elif mode == "binary":
        label = "acne"
        confidence = binary_confidence
    else:
        # Acne is confirmed. Name a type only on per-lesion evidence: the type
        # comes from the boxes, because each box was classified on its own
        # pixels. With a trained detector installed and zero boxes, the only
        # remaining basis would be the whole-image classifier — the same model
        # that cannot separate papule from pustule (F1 0.67 on 8+9 test photos).
        # Naming a type there would print "Pustula 100%" over a photo with no
        # marked lesion, which is exactly the overclaim this project avoids.
        named = _name_type_from_counts(counts)
        if named is not None:
            label = named
            confidence = binary_confidence
        elif detector == "yolo":
            label = "acne"
            confidence = binary_confidence
        else:
            papule = proba_map.get("papule", 0.0)
            pustule = proba_map.get("pustule", 0.0)
            total = papule + pustule
            share = papule / total if total > 0 else 0.5
            if max(share, 1.0 - share) >= TYPE_MARGIN:
                label = "papule" if share > 0.5 else "pustule"
                confidence = max(share, 1.0 - share)
            else:
                label = "acne"
                confidence = binary_confidence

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
