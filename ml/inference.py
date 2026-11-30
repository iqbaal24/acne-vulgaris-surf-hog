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
from PIL import Image

from . import cam, features, labels, lesions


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
    # Class-activation regions the model based its decision on.
    regions: list = field(default_factory=list)
    # Bytes of the annotated image (markers drawn), or None to show the upload.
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


def evidence_regions(image_path: str | Path, label: str) -> list[dict]:
    """Lesions on the photo, ordered by how much the model's evidence supports them.

    Placement comes from a dense redness-blob detector at 512 px, because a
    7x7 activation grid cannot locate a twenty-pixel spot. The activation map is
    still used, but only to rank: candidates inside the region the model found
    convincing are drawn first.

    Nothing is returned for a clear-skin verdict: there is no lesion to point at.
    """
    if label not in ("acne", "papule", "pustule"):
        return []

    try:
        with Image.open(image_path) as source:
            canvas = source.convert("RGB").resize((lesions.DETECT_SIZE, lesions.DETECT_SIZE))
        rgb = np.asarray(canvas)

        cam_map = None
        if cam_available():
            try:
                model = load_cam()
                cam_map = model.cam_map(
                    cam.preprocess_for_cnn(canvas), lesions.DETECT_SIZE, label
                )
            except (OSError, ValueError, KeyError):
                cam_map = None

        return lesions.detect_lesions(rgb, cam=cam_map)
    except (OSError, ValueError):
        # A missing or unreadable image must not break the upload flow.
        return []


# Below this share of the top class, papule and pustule are reported as
# "undetermined" rather than forced into one of them. Measured on the held-out
# split: the two classes are not separable (confusion is symmetric), so a
# confident answer there would be a made-up one.
UNDETERMINED_MARGIN = 0.60

# Conditional margin for naming a type once acne is confirmed: of the acne
# probability mass, the winning type must hold this share. Measured conditional
# probabilities on the test split sit between 0.34 and 0.59, so only a decisive
# few clear this bar and the rest fall back to the neutral acne marker.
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
        # Acne is confirmed. Name the type only if the acne probability mass is
        # decisive between papule and pustule; otherwise stay neutral, because
        # a coin flip coloured red or amber is still a coin flip.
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

    regions = evidence_regions(image_path, label)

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
        regions=regions,
        annotated_image=cam.render_with_markers(
            image_path, regions, label, confidence, binary_label,
            canvas_size=lesions.DETECT_SIZE,
        ),
    )
