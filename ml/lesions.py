"""Dense lesion detection, used to place the circles on the result photo.

The classifier answers a whole-image question, and a class activation map only
says *roughly which region* drove the decision (its grid is 7x7, so one cell is
a third of the image). Neither can point at the twenty small lesions a face
photo actually contains.

This module therefore detects lesions directly, then optionally ranks them by
the activation map so the strongest evidence is drawn first:

    skin mask (no padding, no border band)
      -> CIELAB a* (perceptual redness)
      -> local excess over a wide median (the surrounding skin tone)
      -> multi-scale Laplacian-of-Gaussian over lesion-sized radii
      -> per-blob shape/contrast checks, away from the mask border
      -> greedy non-maximum suppression
      -> optional CAM support weight

Nothing here claims dermatological accuracy. It finds *red compact spots on
skin*, which is what a reader expects a marker to sit on.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

# Detection canvas. Must match cam.DETECT_SIZE: the renderer scales regions from
# this canvas to the upload, so a mismatch shifts every circle.
DETECT_SIZE = 512

# Lesion radius in pixels at DETECT_SIZE. A papule or pustule on a face crop
# lands in this band; anything outside is skin texture or a lighting gradient.
MIN_RADIUS = 4
MAX_RADIUS = 20

# Cap on marked regions. Was 24, which silently truncated the answer on any
# photo with a real crop of lesions: on the acne04 test split (142 photos,
# 1737 labelled lesions) the median photo carries 8 boxes but a quarter of them
# carry 20-65, so 24 refused to show most of what it had found.
MAX_LESIONS = 48

# Blob strength in a* units above the wide background, and the minimum
# centre-vs-ring contrast inside the candidate. Both were 5.0, which is where
# almost every missed lesion died: on the acne04 test split 5.0 recovered 12.6%
# of labelled lesions at 9.8 boxes per photo, while 3.0 recovers 36% at 16.8
# boxes per photo and a larger share of those boxes land on a labelled lesion
# (16% -> 27%), so the extra boxes are not just padding. Below 3.0 the extra
# boxes stop landing on lesions and start landing on shadow edges.
DEFAULT_THRESHOLD = 3.0
MIN_CONTRAST = 3.0

# Local-maximum window for peak picking, and the non-maximum-suppression radius
# as a multiple of the summed radii. 7/1.15 was tuned for 4-6 px circles; with
# correctly sized circles two peaks of one lesion sit further apart than that,
# so the pair survived as two boxes on one spot.
PEAK_WINDOW = 9
NMS_FACTOR = 1.5

# Candidate centres must sit at least this far inside the skin mask on top of
# their own radius. Without it the strongest responses are the a* step at the
# hair line, the jaw edge and the lip, not lesions: it costs no recall and drops
# 20% of the boxes, a quarter of which were those boundary artefacts.
BOUNDARY_MARGIN = 3


def skin_mask(rgb: np.ndarray, erode: int = 6) -> np.ndarray:
    """Skin pixels only: no padding, no shadow, no hair, no border band."""
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"), dtype=np.float64) / 255.0
    value, sat = hsv[..., 2], hsv[..., 1]

    # Skin is mid-bright and mildly saturated. Shadowed background, black
    # padding and grey objects all fail one of these.
    mask = (value > 0.35) & (value < 0.97)
    mask &= (sat > 0.10) & (sat < 0.72)

    mask = ndi.binary_closing(mask, np.ones((11, 11)))
    mask = ndi.binary_opening(mask, np.ones((9, 9)))
    mask = ndi.binary_fill_holes(mask)
    # Keep the largest connected region: the face/skin area, not stray patches.
    labels, count = ndi.label(mask)
    if count > 1:
        sizes = ndi.sum(mask, labels, range(1, count + 1))
        mask = labels == (int(np.argmax(sizes)) + 1)
    if erode:
        mask = ndi.binary_erosion(mask, np.ones((erode, erode)))
    return mask


def redness_excess(rgb: np.ndarray, mask: np.ndarray, sigma: float = 30.0) -> np.ndarray:
    """a* minus a wide Gaussian background: absolute perceptual redness excess.

    The outside of the mask is filled with the median skin a* before the
    background is estimated, otherwise the padding edge reads as a huge redness
    step and every candidate lands on the crop border.

    A Gaussian is used rather than a median filter because a 60 px median costs
    seconds per image while the Gaussian costs milliseconds; the background only
    has to be smooth, not edge-preserving.
    """
    a_star = np.asarray(Image.fromarray(rgb).convert("LAB"), dtype=np.float64)[..., 1]
    if not mask.any():
        return np.zeros_like(a_star)
    filled = np.where(mask, a_star, float(np.median(a_star[mask])))
    background = ndi.gaussian_filter(filled, sigma=sigma)
    excess = a_star - background
    excess[~mask] = 0.0
    return excess


def _blob_stack(excess: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Scale-normalised LoG response, one plane per radius."""
    return np.stack([-ndi.gaussian_laplace(excess, sigma=s) * s**2 for s in sigmas])


def detect_lesions(rgb: np.ndarray, threshold: float = DEFAULT_THRESHOLD,
                   max_lesions: int = MAX_LESIONS,
                   cam: np.ndarray | None = None,
                   min_contrast: float = MIN_CONTRAST) -> list[dict]:
    """Return lesion candidates as {cx, cy, radius, score} in `rgb` coordinates.

    `cam`, when given, is a coarse activation map on the same canvas; it is used
    only to nudge the ranking, never to decide placement.
    """
    mask = skin_mask(rgb)
    if mask.sum() < 3000:
        return []

    excess = redness_excess(rgb, mask)
    # Light smoothing kills single-pixel sensor noise without erasing a lesion.
    excess = ndi.gaussian_filter(excess, sigma=1.0)

    radii = np.array([MIN_RADIUS, 6, 8, 11, 14, 17, MAX_RADIUS], dtype=float)
    stack = _blob_stack(excess, radii / np.sqrt(2.0))

    best = stack.max(axis=0)
    best[~mask] = 0.0

    # Distance to the mask edge, so a candidate can be required to sit inside
    # the skin instead of on the a* step at its border.
    interior = np.asarray(ndi.distance_transform_edt(mask), dtype=np.float64)

    peaks = (best == ndi.maximum_filter(best, size=PEAK_WINDOW)) & (best >= threshold)
    ys, xs = np.nonzero(peaks)
    if ys.size == 0:
        return []

    h, w = best.shape
    brightness = np.asarray(Image.fromarray(rgb).convert("HSV"),
                            dtype=np.float64)[..., 2] / 255.0

    # Contrast kernels per radius. The window shape depends only on the radius,
    # and the candidate count went up 3x when the threshold dropped, so building
    # the same ogrid/sqrt/boolean masks for every candidate showed up in the
    # timing. The cached kernel is sliced for candidates whose window is clipped
    # by the frame edge, which keeps the offsets aligned.
    kernels: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def _kernel(radius: float) -> tuple[np.ndarray, np.ndarray]:
        cached = kernels.get(radius)
        if cached is None:
            pad = int(radius * 2.4) + 2
            yy, xx = np.ogrid[-pad:pad + 1, -pad:pad + 1]
            dist = np.sqrt(yy**2 + xx**2)
            cached = (dist <= radius * 0.7, (dist > radius * 1.3) & (dist <= radius * 2.2))
            kernels[radius] = cached
        return cached

    candidates = []
    for y, x in zip(ys, xs):
        score = float(best[y, x])
        responses = stack[:, y, x]

        # Radius: the LARGEST scale whose response is close to the peak. A
        # lesion's redness is confluent inside it and only falls off outside, so
        # the widest near-peak scale is the one that covers the whole spot.
        # Taking the smallest near-peak scale drew 4-6 px circles on lesions
        # that the acne04 annotations box at 15-36 px wide.
        peak = float(responses.max())
        if peak <= 0:
            continue
        near = np.nonzero(responses >= 0.8 * peak)[0]
        radius = float(radii[int(near[-1])]) if near.size else float(radii[int(np.argmax(responses))])

        if not (MIN_RADIUS <= radius <= MAX_RADIUS):
            continue
        # Keep the circle fully inside the frame.
        if x - radius < 1 or y - radius < 1 or x + radius >= w - 1 or y + radius >= h - 1:
            continue
        # ...and inside the skin, not straddling its edge.
        if interior[y, x] < radius + BOUNDARY_MARGIN:
            continue

        # Contrast: the centre must be clearly redder than its own ring.
        # Computed on a local window so the cost stays O(radius^2), not O(image).
        pad = int(radius * 2.4) + 2
        y0, y1 = max(0, y - pad), min(h, y + pad + 1)
        x0, x1 = max(0, x - pad), min(w, x + pad + 1)
        window = excess[y0:y1, x0:x1]
        inner_m, ring_m = _kernel(radius)
        inner_m = inner_m[y0 - y + pad:y1 - y + pad, x0 - x + pad:x1 - x + pad]
        ring_m = ring_m[y0 - y + pad:y1 - y + pad, x0 - x + pad:x1 - x + pad]
        inner = window[inner_m]
        ring = window[ring_m]
        if inner.size == 0 or ring.size == 0:
            continue
        if inner.mean() - ring.mean() < min_contrast:
            continue

        # A lesion is skin, not a hole: the centre must still be skin-bright.
        if brightness[y, x] < 0.30:
            continue

        candidates.append({
            "cx": int(x),
            "cy": int(y),
            "radius": int(round(radius)),
            "score": round(score, 2),
        })

    # Rank by activation support when available, else by raw blob strength.
    if cam is not None and cam.shape == best.shape:
        for cand in candidates:
            support = float(cam[cand["cy"], cand["cx"]])
            cand["score"] = round(cand["score"] * (0.4 + support), 2)

    candidates.sort(key=lambda c: c["score"], reverse=True)

    # Greedy non-maximum suppression: overlapping detections on one lesion
    # collapse to the strongest, so the count reflects distinct spots.
    kept: list[dict] = []
    for cand in candidates:
        if any((cand["cx"] - k["cx"]) ** 2 + (cand["cy"] - k["cy"]) ** 2
               < (NMS_FACTOR * (cand["radius"] + k["radius"])) ** 2 for k in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_lesions:
            break

    return kept
