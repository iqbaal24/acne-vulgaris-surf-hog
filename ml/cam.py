"""Drawing layer for the classical SURF + HOG + SVM pipeline.

The classifier answers a whole-image question and never localises anything, so
the boxes come from the separate CIELAB redness-blob detector in ml/lesions.py.
This module only turns that detector's output into pixels and legend rows:

    detections [{label, confidence, box}]
      -> one rectangle per detection, coloured by its type
      -> per-type totals for the UI legend
      -> the annotated JPEG (boxes plus a verdict chip)

What the boxes mean, precisely: *red compact spots on skin*, not "lesions a
dermatologist confirmed". The UI says so.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw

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
    "acne": "Kandidat bercak",
    "non-acne": "Normal",
    "undetermined": "Belum pasti",
}


# Canvas size the detector works on. ml/lesions.py scales its regions from this
# canvas to the upload, so the two must agree.
DETECT_SIZE = 512


def marker_color(label: str) -> tuple[int, int, int]:
    return MARKER_COLORS.get(label, MARKER_COLORS["undetermined"])


def marker_label(label: str) -> str:
    return MARKER_LABELS.get(label, label)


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

