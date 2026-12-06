"""Class activation mapping for the CNN backbone.

The three-class SVM answers a whole-image question and never localises anything.
This module answers a narrower, defensible question: given the model's decision,
which regions of the image pushed it that way?

    CAM(x, y, c) = sum_k  w[k, c] * F[k, x, y]

F is the last convolutional feature map (1280 x 7 x 7) and w the linear SVM
weights for class c. The result is a coarse heat map; peaks are refined with a
fine-grained redness blob detector so the marker is not a 32-pixel grid cell.

What the circles mean, precisely: *areas the model used as evidence*, not
"lesions a dermatologist confirmed". The UI says so.
"""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

# Colour per predicted class, chosen so they are distinguishable at a glance and
# each carries meaning: papule is solid inflammation (brick red), pustule has a
# purulent core (amber), nodule/cyst sits deeper (plum), comedone is
# non-inflammatory (slate).
MARKER_COLORS = {
    "papule": (178, 58, 44),
    "pustule": (191, 145, 38),
    "nodule": (125, 63, 152),
    "comedone": (74, 109, 140),
    "acne": (178, 58, 44),
    "non-acne": (58, 108, 88),
    "undetermined": (120, 116, 108),
}

MARKER_LABELS = {
    "papule": "Papula",
    "pustule": "Pustula",
    "nodule": "Nodul",
    "comedone": "Komedo",
    "acne": "Jerawat",
    "non-acne": "Normal",
    "undetermined": "Belum pasti",
}


# Peaks closer than this fraction of the image to a border are discarded: the
# feature map saturates there and the marker would sit on the crop edge.
BORDER_MARGIN = 0.10

# Canvas size the activation map is upsampled onto.
DETECT_SIZE = 512


def marker_color(label: str) -> tuple[int, int, int]:
    return MARKER_COLORS.get(label, MARKER_COLORS["undetermined"])


def marker_label(label: str) -> str:
    return MARKER_LABELS.get(label, label)


def _smooth_cam(cam: np.ndarray, size: int) -> np.ndarray:
    """Upsample the coarse map to `size` and blur it into smooth regions."""
    small = (cam * 255).astype(np.uint8)
    big = np.asarray(
        Image.fromarray(small).resize((size, size), Image.BICUBIC), dtype=np.float64
    ) / 255.0
    return ndi.gaussian_filter(big, sigma=size * 0.028)


def find_regions(cam: np.ndarray, size: int, threshold: float = 0.55,
                 max_regions: int = 4) -> list[dict]:
    """Peaks of the smoothed CAM, in pixel coordinates of a `size` canvas.

    Peaks near the border are clamped inward rather than discarded: the feature
    map saturates at the edges, so the strongest evidence frequently sits there
    and dropping it left detected acne with no marker at all.
    """
    smooth = _smooth_cam(cam, size)
    window = max(9, int(size * 0.12))

    hits = (smooth == ndi.maximum_filter(smooth, size=window)) & (smooth >= threshold)
    ys, xs = np.nonzero(hits)
    if ys.size == 0:
        return []

    radius = int(round(size * 0.085))
    margin = radius + 4
    out = []
    for y, x in zip(ys, xs):
        out.append({
            "cx": int(np.clip(x, margin, size - margin)),
            "cy": int(np.clip(y, margin, size - margin)),
            "radius": radius,
            "score": round(float(smooth[y, x]), 3),
        })

    out.sort(key=lambda d: d["score"], reverse=True)

    kept: list[dict] = []
    for cand in out:
        if any((cand["cx"] - k["cx"]) ** 2 + (cand["cy"] - k["cy"]) ** 2
               < (1.6 * cand["radius"]) ** 2 for k in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_regions:
            break
    return kept


def marker_key(label: str, binary_label: str) -> str:
    """Which marker colour applies: the named type, else a neutral acne colour.

    The binary decision decides *whether* to draw. The three-class decision only
    decides *which colour*, and falls back to the neutral acne colour when the
    type is not confident enough to name.
    """
    if label in ("papule", "pustule"):
        return label
    if label == "acne" or binary_label == "acne":
        return "acne"
    return "non-acne"


def draw_detections(image: Image.Image, detections: list[dict], scale: float) -> None:
    """Draw one box per detection on an RGB image, in place.

    Each box takes the colour of its own type, so a photo with a papule and a
    pustule shows both colours at once — unlike the old whole-image marker,
    which painted every circle with the single verdict colour.
    """
    if not detections:
        return

    draw = ImageDraw.Draw(image)
    width = max(2, int(min(image.size) * 0.0045))

    for detection in detections:
        x1, y1, x2, y2 = (value * scale for value in detection["box"])
        draw.rectangle([x1, y1, x2, y2], outline=marker_color(detection["label"]),
                       width=width)


def legend_entries(detections: list[dict]) -> list[dict]:
    """Per-type totals for the UI legend, ordered by count then by type name.

    Only types that actually appear are returned: an empty row for a lesion the
    photo does not contain is noise.
    """
    totals: dict[str, int] = {}
    for detection in detections:
        totals[detection["label"]] = totals.get(detection["label"], 0) + 1

    rows = [
        {
            "label": label,
            "name": MARKER_LABELS.get(label, label),
            "count": count,
            "color": "#%02x%02x%02x" % marker_color(label),
        }
        for label, count in totals.items()
    ]
    rows.sort(key=lambda row: (-row["count"], row["name"]))
    return rows



class CamModel:
    """Loads a conv feature extractor plus the linear weights to attribute with.

    When the served classifier is itself linear (the CNN bundle's best kernel),
    its own coefficients are used, so the markers explain the exact decision the
    user sees. The separate `svm_cam.joblib` probe is only a fallback for a
    non-linear served model.
    """

    def __init__(self, served_bundle: Path, conv_path: Path,
                 fallback_bundle: Path | None = None):
        self.conv_path = conv_path
        self.bundle = joblib.load(served_bundle)

        model = self.bundle.get("model")
        if getattr(model, "coef_", None) is None:
            if fallback_bundle is None or not fallback_bundle.is_file():
                raise ValueError("served model has no linear weights and no fallback")
            self.bundle = joblib.load(fallback_bundle)

        self._session = None

    @property
    def session(self):
        if self._session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(self.conv_path), opts, providers=["CPUExecutionProvider"]
            )
        return self._session

    def feature_map(self, tensor: np.ndarray) -> np.ndarray:
        out = self.session.run([self.bundle["conv_tensor"]],
                               {self.bundle["input"]: tensor})[0]
        return out[0]

    def class_weights(self, class_index: int) -> np.ndarray:
        """Effective weight vector for one class, in raw feature space.

        SVC with three classes stores `coef_` as one row per *pair* (ovo):
        row 0 = class 0 vs 1, row 1 = 0 vs 2, row 2 = 1 vs 2. Indexing it by the
        class label is wrong and yields an all-negative map that ReLU wipes to
        zero. sklearn's decision_function for class c adds the pairs where c is
        the second class and subtracts the pairs where c is the first, so the
        same combination gives the weight vector to attribute with.
        """
        model = self.bundle["model"]
        coef = model.coef_

        if coef.shape[0] == len(model.classes_):
            # LinearSVC-style one-vs-rest: already one row per class.
            weights = coef[class_index]
        else:
            classes = list(model.classes_)
            weights = np.zeros(coef.shape[1], dtype=coef.dtype)
            pair = 0
            for i in range(len(classes)):
                for j in range(i + 1, len(classes)):
                    if j == classes[class_index]:
                        weights = weights + coef[pair]
                    elif i == classes[class_index]:
                        weights = weights - coef[pair]
                    pair += 1

        # coef_ lives in scaled space; divide by the per-feature std so it
        # applies to raw pooled features.
        return weights / self.bundle["scaler"].scale_

    def cam_map(self, tensor: np.ndarray, size: int,
                label: str | None = None) -> np.ndarray:
        """Upsampled activation map (0..1) on a `size` canvas, or zeros.

        Used as a ranking hint for lesion detection, not as a locator: the grid
        is 7x7, so it can say "the evidence is around here" but not "this pixel".
        """
        fmap = self.feature_map(tensor)
        pooled = fmap.mean(axis=(1, 2))
        scaled = self.bundle["scaler"].transform(pooled[None])
        predicted = int(self.bundle["model"].predict(scaled)[0])
        classes = [int(c) for c in self.bundle["model"].classes_]
        names = self.bundle["classes"]

        if label in names:
            weights = self.class_weights(classes.index(names.index(label)))
        elif label == "acne":
            weights = sum(
                self.class_weights(classes.index(names.index(name)))
                for name in ("papule", "pustule")
                if name in names
            )
        else:
            weights = self.class_weights(predicted)

        cam = np.maximum(np.tensordot(weights, fmap, axes=(0, 0)), 0)
        if cam.max() <= 0 and label in ("papule", "pustule"):
            weights = sum(
                self.class_weights(classes.index(names.index(name)))
                for name in ("papule", "pustule")
                if name in names
            )
            cam = np.maximum(np.tensordot(weights, fmap, axes=(0, 0)), 0)
        if cam.max() <= 0:
            return np.zeros((size, size), dtype=np.float64)
        return _smooth_cam(cam / cam.max(), size)

    def regions(self, tensor: np.ndarray, size: int,
                label: str | None = None) -> list[dict]:
        """Coarse activation peaks. Kept for callers that only need a hint."""
        return find_regions(self.cam_map(tensor, size, label), size)


def preprocess_for_cnn(image: Image.Image) -> np.ndarray:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[None].astype(np.float32)


def render_result(image_path: str | Path, detections: list[dict], label: str,
                  confidence: float) -> io.BytesIO:
    """Return the annotated JPEG: verdict chip plus one box per detected lesion.

    Boxes must already be in upload pixel coordinates, so the caller owns the
    conversion from whatever canvas the detector worked on.
    """
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    draw_detections(image, detections, scale=1.0)

    draw = ImageDraw.Draw(image)
    accent = marker_color(label)
    caption = f"{MARKER_LABELS.get(label, label)} {confidence * 100:.0f}%"
    padding = max(6, int(min(image.size) * 0.012))
    text_width = draw.textlength(caption)
    draw.rectangle(
        [8, 8, 8 + text_width + padding * 2, 8 + 14 + padding * 2], fill=accent
    )
    draw.text((8 + padding, 8 + padding), caption, fill=(255, 255, 255))

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    return buffer

