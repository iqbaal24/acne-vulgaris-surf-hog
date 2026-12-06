"""YOLO lesion detector: finds each acne lesion and names its type.

This replaces the heuristic blob detector as the primary source of boxes. A
trained detector answers the question the heuristic could only approximate:
*where is a lesion, and which kind is it* — with a box and a class, instead of a
red spot that might equally be a scar or a shadow.

The model is served through ONNX Runtime so the web process needs neither torch
nor ultralytics; `requirements.txt` stays at what the app actually imports.

Model contract
--------------
Input   float32 ``[1, 3, S, S]``, RGB, scaled to 0..1, letterboxed (aspect kept,
        grey padding), where ``S`` is the export size recorded in the sidecar.
Output  ``[1, 4 + nc, N]`` raw logits (YOLOv8 head) — decoded and filtered here.

Boxes come back in *upload* pixel coordinates, so the caller can draw them on the
original photo without knowing anything about the letterbox.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

# Model class name -> the label vocabulary the app speaks (ml/labels.py).
# The dataset groups lesions the way dermatology scores acne; the names differ
# slightly from the app's singular labels, hence the explicit map.
CLASS_MAP = {
    "papules": "papule",
    "pustules": "pustule",
    "nodules and cysts": "nodule",
    "whitehead and blackhead": "comedone",
    # Tolerate a single-class export ("Acne") so an older checkpoint still runs.
    "acne": "acne",
}

# Letterbox padding value, matching Ultralytics' training-time fill.
PAD_VALUE = 114


@dataclass
class Detection:
    """One lesion: a box in upload pixels plus its type and score."""

    label: str
    confidence: float
    box: list[int]  # [x1, y1, x2, y2], upload pixels


@dataclass
class DetectorConfig:
    model_path: Path
    input_size: int = 640
    names: dict[int, str] = field(default_factory=dict)


def _letterbox(image: Image.Image, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect, pad to a square, return (tensor, scale, pad_x, pad_y)."""
    width, height = image.size
    scale = min(size / width, size / height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (size, size), (PAD_VALUE, PAD_VALUE, PAD_VALUE))
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))[None]
    return np.ascontiguousarray(tensor), scale, pad_x, pad_y


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Greedy non-maximum suppression; returns kept indices, best first."""
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    keep: list[int] = []
    while order.size:
        best = int(order[0])
        keep.append(best)
        if order.size == 1:
            break
        rest = order[1:]

        x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)

        union = areas[best] + areas[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
        order = rest[iou <= iou_threshold]
    return keep


class YoloDetector:
    """Loads the exported ONNX model once and detects lesions per image."""

    def __init__(self, config: DetectorConfig):
        import onnxruntime as ort

        self.config = config
        options = ort.SessionOptions()
        # The web request is short; more threads than cores only adds contention.
        options.intra_op_num_threads = 2
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(config.model_path), options, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    @classmethod
    def from_path(cls, model_path: Path) -> "YoloDetector":
        """Build a detector, reading the export sidecar for size and class names."""
        sidecar = model_path.with_suffix(".json")
        size, names = 640, {}
        if sidecar.is_file():
            meta = json.loads(sidecar.read_text())
            size = int(meta.get("imgsz", size))
            names = {int(k): v for k, v in meta.get("names", {}).items()}
        return cls(DetectorConfig(model_path=model_path, input_size=size, names=names))

    def detect(
        self,
        image_path: str | Path,
        confidence: float = 0.10,
        iou: float = 0.45,
        max_detections: int = 60,
    ) -> list[Detection]:
        """Run the model and return lesions in upload pixel coordinates.

        The default confidence is 0.10 rather than Ultralytics' 0.25 because this
        model detects lesions only a few dozen pixels wide and is deliberately
        under-confident. Measured on 40 test photos with IoU 0.30 matching
        against the annotations:

            conf  precision  recall   F1
            0.03    0.270     0.750   0.397
            0.05    0.360     0.670   0.469
            0.08    0.438     0.530   0.480
            0.10    0.495     0.460   0.477
            0.15    0.635     0.330   0.434
            0.25    0.900     0.090   0.164

        F1 is flat between 0.08 and 0.10 and collapses above 0.15, so 0.10 is the
        balanced choice; the old 0.25 default threw away half the true lesions.
        """
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        width, height = image.size

        tensor, scale, pad_x, pad_y = _letterbox(image, self.config.input_size)
        raw = self.session.run(None, {self.input_name: tensor})[0]

        boxes, scores, classes = self._decode(raw, confidence)
        if boxes.shape[0] == 0:
            return []

        # Class-aware suppression: two overlapping boxes of different types are
        # a real disagreement worth showing, not a duplicate to delete.
        keep: list[int] = []
        for class_id in np.unique(classes):
            mask = np.nonzero(classes == class_id)[0]
            local = _nms(boxes[mask], scores[mask], iou)
            keep.extend(int(mask[i]) for i in local)

        keep.sort(key=lambda i: float(scores[i]), reverse=True)
        keep = keep[:max_detections]

        results: list[Detection] = []
        for index in keep:
            x1, y1, x2, y2 = boxes[index]
            # Undo the letterbox, then clamp to the photo.
            x1 = (x1 - pad_x) / scale
            y1 = (y1 - pad_y) / scale
            x2 = (x2 - pad_x) / scale
            y2 = (y2 - pad_y) / scale
            box = [
                int(round(min(max(v, 0), limit)))
                for v, limit in ((x1, width), (y1, height), (x2, width), (y2, height))
            ]
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                continue

            raw_name = self.config.names.get(int(classes[index]), "")
            results.append(
                Detection(
                    label=CLASS_MAP.get(raw_name.lower(), "acne"),
                    confidence=round(float(scores[index]), 3),
                    box=box,
                )
            )
        return results

    def _decode(self, raw: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Turn the raw head output into (boxes xyxy, scores, class ids).

        YOLOv8 emits ``[1, 4 + nc, N]``; some exports transpose it to
        ``[1, N, 4 + nc]``. Both are accepted by comparing the two axes against
        the number of classes.
        """
        prediction = raw[0]
        # YOLOv8 emits [4 + nc, N]; some exports transpose it to [N, 4 + nc].
        # The anchors axis (8400) is always far larger than 4 + nc, so the
        # comparison identifies the layout without needing the class count.
        if prediction.shape[0] < prediction.shape[1]:
            prediction = prediction.T

        boxes_cxcywh = prediction[:, :4]
        class_scores = prediction[:, 4:]
        if class_scores.shape[1] == 0:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

        best = class_scores.argmax(axis=1)
        scores = class_scores[np.arange(class_scores.shape[0]), best]

        selected = scores >= threshold
        if not selected.any():
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)

        cx, cy, w, h = boxes_cxcywh[selected].T
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        return boxes, scores[selected], best[selected]
