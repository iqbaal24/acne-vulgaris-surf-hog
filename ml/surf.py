"""SURF (Speeded Up Robust Features) implemented with NumPy integral images.

The paper's pipeline needs two things from SURF: a keypoint response in the
Hessian determinant scale (the paper filters keypoints with det(H) >= 1000) and
a 64-dimension descriptor built from Haar wavelet responses on a 4x4 subregion
grid. OpenCV ships SURF only in builds compiled with OPENCV_ENABLE_NONFREE, so
the detector and descriptor are implemented here directly on integral images.

Box filters approximate the Gaussian second-order derivatives exactly as in
Bay, Tuytelaars & Van Gool (ECCV 2006):

    Dxx = [-1 | +2 | -1]   Dyy = [-1 | +2 | -1]^T   Dxy = checkerboard

Each response is divided by the area of one of its three regions, so the
response is expressed in intensity units and det(H) stays in the same order of
magnitude as the reference implementation. A uniform patch therefore yields
det(H) = 0 and a contrast step of g yields roughly g^2.
"""

from __future__ import annotations

import numpy as np

# SURF weights the mixed derivative by 0.9 to balance the box approximation.
DXY_WEIGHT = 0.9

# Filter sizes of the first octave. Each octave doubles the filter size.
_BASE_FILTER_SIZES = (9, 15, 21, 27)


def integral_image(gray: np.ndarray) -> np.ndarray:
    """Return the summed-area table with a zero row and column on top/left."""
    return np.pad(gray.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def _box_sum(ii: np.ndarray, y0, x0, y1, x1):
    """Sum of the rectangle [y0, y1) x [x0, x1) using four table lookups."""
    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift an array, filling the vacated border with zeros."""
    out = np.zeros_like(a)
    h, w = a.shape
    out[max(dy, 0) : h + min(dy, 0), max(dx, 0) : w + min(dx, 0)] = a[
        max(-dy, 0) : h + min(-dy, 0), max(-dx, 0) : w + min(-dx, 0)
    ]
    return out


def _window(ii: np.ndarray, y0: int, x0: int, h: int, w: int) -> np.ndarray:
    """Sum over every h x w window whose top-left corner starts at (y0, x0).

    Windows that do not fit inside the image are left at zero. Clamping the
    table indices instead would return a partial area divided by the full one,
    which turns the image border into a fake edge and invents keypoints on a
    perfectly uniform patch.
    """
    rows = ii.shape[0] - 1
    cols = ii.shape[1] - 1
    out = np.zeros((rows, cols), dtype=np.float64)

    y_max = rows - (y0 + h)
    x_max = cols - (x0 + w)
    if y_max <= 0 or x_max <= 0:
        return out

    y1 = slice(y0 + h, y0 + h + y_max)
    y0s = slice(y0, y0 + y_max)
    x1 = slice(x0 + w, x0 + w + x_max)
    x0s = slice(x0, x0 + x_max)

    out[:y_max, :x_max] = (
        ii[y1, x1] - ii[y0s, x1] - ii[y1, x0s] + ii[y0s, x0s]
    )
    return out


def _hessian(ii: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dxx, Dyy and Dxy responses for one filter size, normalised per region."""
    lobe = size // 3
    norm = float(lobe * lobe)

    # Dxx: three vertical lobes side by side (-1, +2, -1), full height.
    left = _window(ii, 0, 0, size, lobe)
    middle = _window(ii, 0, lobe, size, lobe)
    right = _window(ii, 0, 2 * lobe, size, lobe)
    dxx = (-left + 2.0 * middle - right) / norm

    # Dyy: the same shape rotated 90 degrees.
    top = _window(ii, 0, 0, lobe, size)
    centre = _window(ii, lobe, 0, lobe, size)
    bottom = _window(ii, 2 * lobe, 0, lobe, size)
    dyy = (-top + 2.0 * centre - bottom) / norm

    # Dxy: four quadrants in a checkerboard, each lobe x lobe.
    a = _window(ii, 0, 0, lobe, lobe)
    b = _window(ii, 0, lobe, lobe, lobe)
    c = _window(ii, lobe, 0, lobe, lobe)
    d = _window(ii, lobe, lobe, lobe, lobe)
    dxy = (a - b - c + d) / norm

    return dxx, dyy, dxy


def _determinant(ii: np.ndarray, size: int) -> np.ndarray:
    dxx, dyy, dxy = _hessian(ii, size)
    return dxx * dyy - (DXY_WEIGHT * dxy) ** 2


def _layer_responses(gray: np.ndarray, octaves: int = 3):
    """Yield (octave, index, filter_size, det) for every scale layer."""
    for octave in range(octaves):
        step = 2**octave
        # Downsample by taking every `step`-th pixel; keeps the cost bounded
        # while covering a wide range of lesion sizes.
        layer = gray[::step, ::step]
        if min(layer.shape) < 12:
            break
        ii = integral_image(layer)
        for index, base in enumerate(_BASE_FILTER_SIZES):
            size = base + 6 * index + 12 * octave
            if size >= min(layer.shape) - 1:
                continue
            yield octave, index, size, _determinant(ii, size)


def _non_max_suppression(det: np.ndarray, radius: int = 2) -> np.ndarray:
    """Keep pixels that are the local maximum in a (2r+1)^2 neighbourhood."""
    keep = np.ones_like(det, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            keep &= det >= _shift(det, dy, dx)
    keep[0, :] = keep[-1, :] = keep[:, 0] = keep[:, -1] = False
    return keep


def detect(gray: np.ndarray, threshold: float = 1000.0, octaves: int = 3,
           max_keypoints: int = 200) -> list[dict]:
    """Detect Hessian keypoints with det(H) >= threshold.

    Returns a list of dicts sorted by descending response, each holding the
    keypoint position in original image coordinates and its scale.
    """
    candidates: list[dict] = []

    for octave, index, size, det in _layer_responses(gray, octaves):
        mask = _non_max_suppression(det) & (det >= threshold)
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            continue
        step = 2**octave
        responses = det[ys, xs]
        # Keep only the strongest peaks of this layer to bound the total work.
        if responses.size > max_keypoints:
            order = np.argsort(responses)[-max_keypoints:]
            ys, xs, responses = ys[order], xs[order], responses[order]
        for y, x, response in zip(ys, xs, responses):
            candidates.append(
                {
                    "x": float(x * step),
                    "y": float(y * step),
                    "scale": float(size * step),
                    "octave": octave,
                    "layer": index,
                    "response": float(response),
                }
            )

    candidates.sort(key=lambda kp: kp["response"], reverse=True)
    return candidates[:max_keypoints]


def _haar(img: np.ndarray, x: float, y: float, size: int) -> tuple[float, float]:
    """Horizontal and vertical Haar wavelet responses at (x, y)."""
    x, y = int(round(x)), int(round(y))
    half = max(2, size // 2)
    top = max(0, y - half)
    left = max(0, x - half)
    bottom = min(img.shape[0], y + half)
    right = min(img.shape[1], x + half)
    if bottom - top < 2 or right - left < 2:
        return 0.0, 0.0
    patch = img[top:bottom, left:right]
    mid_y = (bottom - top) // 2
    mid_x = (right - left) // 2
    dx = patch[:, mid_x:].sum() - patch[:, :mid_x].sum()
    dy = patch[mid_y:, :].sum() - patch[:mid_y, :].sum()
    return float(dx), float(dy)


def describe(gray: np.ndarray, keypoint: dict, subregions: int = 4) -> np.ndarray:
    """64-dimension descriptor: 4x4 subregions x (sum dx, sum dy, |dx|, |dy|)."""
    size = max(8.0, keypoint["scale"] * 1.2)
    step = size / subregions
    values = np.zeros((subregions, subregions, 4), dtype=np.float64)

    for i in range(subregions):
        for j in range(subregions):
            cx = keypoint["x"] - size / 2 + (j + 0.5) * step
            cy = keypoint["y"] - size / 2 + (i + 0.5) * step
            dx_sum = dy_sum = abs_dx = abs_dy = 0.0
            for sy in (-0.25, 0.25):
                for sx in (-0.25, 0.25):
                    dx, dy = _haar(gray, cx + sx * step, cy + sy * step,
                                   max(2, int(step / 2)))
                    dx_sum += dx
                    dy_sum += dy
                    abs_dx += abs(dx)
                    abs_dy += abs(dy)
            values[i, j] = (dx_sum, dy_sum, abs_dx, abs_dy)

    vector = values.reshape(-1)
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector
