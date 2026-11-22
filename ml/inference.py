"""Inference entry point.

The contract in this file is the seam between the web app and the model, and it
does not change when the real weights arrive:

    predict(image_path) -> Prediction(detections=[{label, confidence, bbox}])

`bbox` is [x1, y1, x2, y2] in pixel coordinates of the original image.

While no weights file exists, `predict` returns an empty result so the whole web
flow (upload, save, result page, history) can be built and tested on its own.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

from django.conf import settings


@dataclass
class Prediction:
    detections: list[dict] = field(default_factory=list)
    # Bytes of the annotated image (bounding boxes drawn), or None to display the
    # original upload instead.
    annotated_image: io.BytesIO | None = None


_model = None


def weights_path() -> Path:
    return Path(settings.ML_WEIGHTS_DIR) / settings.ML_WEIGHTS_FILENAME


def model_available() -> bool:
    return weights_path().is_file()


def load_model():
    """Load the YOLO model once per process."""
    global _model
    if _model is None:
        from ultralytics import YOLO  # imported lazily: torch is heavy

        _model = YOLO(str(weights_path()))
    return _model


def predict(image_path: str | Path) -> Prediction:
    if not model_available():
        # No weights yet: keep the app usable instead of raising.
        return Prediction()

    model = load_model()
    results = model.predict(
        source=str(image_path),
        conf=settings.ML_CONFIDENCE_THRESHOLD,
        verbose=False,
    )
    result = results[0]

    names = result.names
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = (round(float(v), 1) for v in box.xyxy[0].tolist())
        detections.append(
            {
                "label": names[int(box.cls)],
                "confidence": round(float(box.conf), 4),
                "bbox": [x1, y1, x2, y2],
            }
        )

    return Prediction(
        detections=detections,
        annotated_image=io.BytesIO(result.plot()[:, :, ::-1].tobytes()),
    )
