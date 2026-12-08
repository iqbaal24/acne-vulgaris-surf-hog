"""Preprocessing, SURF/HOG feature extraction and feature fusion.

Pipeline (mirrors the reference journal, plus a documented colour extension):

    RGB -> grayscale -> resize 256x256 (bicubic | bilinear | lanczos3)
        -> SURF keypoints, det(H) >= 1000
        -> ROI box around the strongest fine-scale keypoint
        -> HOG on the ROI resized to 64x64 (cellsize 4 | 8 | 16 | 32)
        -> fuse SURF descriptor (64) with the HOG vector

The journal drops colour when it converts to grayscale. A pustule is defined by
a purulent (bright, desaturated) core inside a red halo, and that contrast is
exactly what HOG's block normalisation removes, so a 10-value colour summary of
the same ROI is fused in as well. Both feature sets are kept apart in
`extract()` so the research page can report the journal configuration and the
extension separately.

This module imports no Django so the training scripts can use it directly.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.feature import hog

from . import surf

# Working resolution for keypoint detection: high enough to keep lesion texture,
# small enough to keep CPU inference in the hundreds of milliseconds.
WORK_SIZE = 256

# The paper's ROI normalisation size for the HOG stage.
ROI_SIZE = 64

INTERPOLATIONS = {
    "bicubic": Image.BICUBIC,
    "bilinear": Image.BILINEAR,
    "lanczos3": Image.LANCZOS,
}

CELL_SIZES = (4, 8, 16, 32)

KERNELS = ("linear", "polynomial", "rbf")

# det(H) threshold used in the journal to accept a keypoint.
DEFAULT_THRESHOLD = 1000.0

# Hard cap on keypoints per image. Real photos hit it (a face produces 200-550
# above det(H) >= 1000), so the UI must render it as "at least this many" rather
# than as a measurement — see detector/models.py -> keypoints_display.
MAX_KEYPOINTS = 200

# ROI padding around the keypoint scale.
ROI_PADDING = 2.0


def open_rgb(image) -> Image.Image:
    """Open a path, file object, PIL image or numpy array and return it as RGB."""
    if isinstance(image, np.ndarray):
        array = image
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        return Image.fromarray(array).convert("RGB")
    if (isinstance(image, (str, bytes))
            or hasattr(image, "__fspath__")
            or hasattr(image, "read")):
        img = Image.open(image)
    else:
        img = image
    return img.convert("RGB")


def load_gray(image, size: int = WORK_SIZE, interpolation: str = "lanczos3") -> np.ndarray:
    """Preprocessed grayscale array: RGB -> L -> resize with the given filter."""
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f"Unknown interpolation: {interpolation}")
    img = open_rgb(image)
    return np.asarray(
        img.convert("L").resize((size, size), INTERPOLATIONS[interpolation]),
        dtype=np.float64,
    )


def apply_clahe(gray: np.ndarray) -> np.ndarray:
    """CLAHE-transformed copy of an image, in the 0-255 range."""
    from skimage.exposure import equalize_adapthist

    normalised = gray / 255.0 if gray.max() > 1.5 else gray
    return equalize_adapthist(normalised, clip_limit=0.01) * 255.0


def keypoints(gray: np.ndarray, threshold: float = DEFAULT_THRESHOLD,
              octaves: int = 3, max_keypoints: int = MAX_KEYPOINTS) -> list[dict]:
    return surf.detect(gray, threshold=threshold, octaves=octaves,
                       max_keypoints=max_keypoints)


def roi_from_keypoint(keypoint: dict, shape: tuple[int, int],
                      padding: float = ROI_PADDING) -> tuple[int, int, int, int]:
    """Square ROI box (x1, y1, x2, y2) centred on a keypoint, clipped to bounds."""
    h, w = shape
    half = max(6.0, keypoint["scale"] * padding)
    cx, cy = keypoint["x"], keypoint["y"]
    x1 = int(max(0, round(cx - half)))
    y1 = int(max(0, round(cy - half)))
    x2 = int(min(w, round(cx + half)))
    y2 = int(min(h, round(cy + half)))
    if x2 - x1 < 8:
        x2 = min(w, x1 + 8)
    if y2 - y1 < 8:
        y2 = min(h, y1 + 8)
    return x1, y1, x2, y2


def lesion_roi(gray: np.ndarray, kps: list[dict]) -> dict | None:
    """Keypoint that anchors the ROI.

    The strongest Hessian response usually sits on a coarse-scale blob, which
    makes the ROI the whole frame. The lesion is a fine structure, so the
    strongest keypoint among the smallest filter sizes is used instead, and the
    strongest overall is kept as a fallback.
    """
    if not kps:
        return None
    fine = [kp for kp in kps if kp["octave"] == 0]
    return fine[0] if fine else kps[0]


def crop_rgb(img: Image.Image, bbox: tuple[int, int, int, int],
             source_size: int = WORK_SIZE, size: int = ROI_SIZE) -> np.ndarray:
    """Crop the ROI from the original-resolution image and resize to `size`."""
    x1, y1, x2, y2 = bbox
    scale = img.size[0] / source_size
    box = (int(x1 * scale), int(y1 * scale), int(x2 * scale), int(y2 * scale))
    if box[2] - box[0] < 2 or box[3] - box[1] < 2:
        box = (0, 0, img.size[0], img.size[1])
    return np.asarray(img.crop(box).resize((size, size)), dtype=np.uint8)


def hog_vector(patch_gray: np.ndarray, cell_size: int = 8) -> np.ndarray:
    """9-orientation HOG with 2x2 block normalisation on the ROI patch."""
    return hog(
        patch_gray,
        orientations=9,
        pixels_per_cell=(cell_size, cell_size),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float64)


def colour_vector(patch_rgb: np.ndarray) -> np.ndarray:
    """Redness / purulent-core summary of the ROI (extension, see module doc)."""
    arr = patch_rgb.astype(np.float64) / 255.0
    hsv = np.asarray(Image.fromarray(patch_rgb).convert("HSV"), dtype=np.float64) / 255.0
    red = arr[..., 0] - arr[..., 1]
    value, sat = hsv[..., 2], hsv[..., 1]

    core = (value > np.percentile(value, 90)) & (sat < 0.35) & (red < 0.25)
    halo = red > np.percentile(red, 70)

    return np.array([
        red.mean(),
        red.std(),
        float(np.percentile(red, 95)),
        float(core.mean()),
        float(core.sum()) / max(1.0, float(halo.sum())),
        float(np.percentile(value, 99) - np.median(value)),
        float(np.percentile(sat, 10)),
        sat.mean(),
        value.mean(),
        value.std(),
    ])


def hog_dimension(cell_size: int, size: int = ROI_SIZE) -> int:
    """Length of the HOG vector for a 64x64 ROI and a given cellsize."""
    cells = size // cell_size
    blocks = max(1, cells - 1)
    return blocks * blocks * 4 * 9


def extract(image, interpolation: str = "lanczos3", cell_size: int = 8,
            threshold: float = DEFAULT_THRESHOLD,
            max_keypoints: int = MAX_KEYPOINTS,
            roi_keypoints: int = 1) -> dict:
    """Full SURF -> ROI -> HOG -> fusion for one image.

    `roi_keypoints` controls how many of the strongest fine-scale keypoints
    contribute: 1 is the journal's single-anchor ROI, >1 averages the SURF
    descriptor, HOG and colour blocks over that many ROIs. Averaging was
    measured on the same folds (see results/best.json): three-class CV
    macro-F1 76.26 -> 78.92 and binary test accuracy 90.16 -> 98.36.

    Returns the fused vectors plus the metadata the UI and the evaluation
    scripts need (keypoint count, ROI box, strongest response).
    """
    img = open_rgb(image)
    gray = load_gray(img, interpolation=interpolation)
    kps = keypoints(gray, threshold=threshold, max_keypoints=max_keypoints)
    anchor = lesion_roi(gray, kps)

    empty_hog = np.zeros(hog_dimension(cell_size))
    if anchor is None:
        # No keypoint above det(H) >= threshold: the journal treats this as
        # "no acne", so every feature block is the zero vector.
        return {
            "surf": np.zeros(64),
            "hog": empty_hog,
            "colour": np.zeros(10),
            "features": np.zeros(64 + len(empty_hog)),
            "features_full": np.zeros(64 + len(empty_hog) + 10),
            "bbox": None,
            "keypoints": 0,
            "strongest": 0.0,
            "patches": [],
        }

    fine = [kp for kp in kps if kp["octave"] == 0] or kps
    anchors = fine[: max(1, int(roi_keypoints))]

    boxes, surf_blocks, hog_blocks, colour_blocks, patches = [], [], [], [], []
    for keypoint in anchors:
        box = roi_from_keypoint(keypoint, gray.shape)
        patch = crop_rgb(img, box)
        grey = np.asarray(Image.fromarray(patch).convert("L"), dtype=np.float64)
        boxes.append(box)
        patches.append(grey)
        surf_blocks.append(surf.describe(gray, keypoint))
        hog_blocks.append(hog_vector(grey, cell_size))
        colour_blocks.append(colour_vector(patch))

    surf_vector = np.mean(surf_blocks, axis=0)
    hog_feature = np.mean(hog_blocks, axis=0)
    colour_feature = np.mean(colour_blocks, axis=0)
    bbox = boxes[0]

    # Blocks are fused raw: the StandardScaler inside the model bundle does the
    # scaling, so training and inference must see the same untouched values.
    return {
        "surf": surf_vector,
        "hog": hog_feature,
        "colour": colour_feature,
        # Journal configuration: SURF + HOG only.
        "features": np.concatenate([surf_vector, hog_feature]),
        # Extension: SURF + HOG + colour.
        "features_full": np.concatenate([surf_vector, hog_feature, colour_feature]),
        "bbox": bbox,
        "keypoints": len(kps),
        "strongest": kps[0]["response"],
        # Grayscale ROIs the blocks were computed from, so the training script
        # can derive other HOG grids without reopening the image.
        "patches": patches,
    }


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation between two feature vectors, as used in the paper.

    Returns 0.0 when either vector is constant, which is the honest answer for
    a degenerate (all-zero) feature vector.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])
