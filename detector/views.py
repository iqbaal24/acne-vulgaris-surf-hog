import json
import logging
import math
import time
from pathlib import Path

from django.conf import settings
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from ml import labels
from ml.inference import model_available, predict

from .forms import ImageUploadForm
from .models import Detection

logger = logging.getLogger(__name__)


def home(request):
    """Landing page: what AcneVision does, the pipeline and the classes."""
    return render(
        request,
        "detector/home.html",
        {
            "model_ready": model_available(),
            "surf_best": _load_json("best.json"),
            "recent": Detection.objects.filter(error="")[:3],
            "total_scans": Detection.objects.count(),
        },
    )


def index(request):
    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            detection = Detection(image=form.cleaned_data["image"])
            detection.mode = form.cleaned_data["mode"]
            detection.save()

            started = time.perf_counter()
            try:
                result = predict(detection.image.path, mode=detection.mode)
            except Exception as exc:  # noqa: BLE001 - never 500 on one bad photo
                # The upload is already stored, so the row stays; recording the
                # failure lets the result page say what happened instead of
                # rendering default field values as if they were a verdict.
                logger.exception("Inference failed for detection %s", detection.pk)
                detection.error = f"{type(exc).__name__}: {exc}"[:255]
                detection.save(update_fields=["error"])
                return redirect("detector:result", pk=detection.pk)

            elapsed_ms = int((time.perf_counter() - started) * 1000)

            detection.label = result.label
            detection.confidence = result.confidence
            detection.probabilities = result.probabilities
            detection.binary_label = result.binary_label
            detection.binary_confidence = result.binary_confidence
            detection.roi = result.roi or []
            detection.lesions = result.lesions or []
            detection.detector = result.detector
            detection.keypoints = result.keypoints
            detection.strongest = result.strongest
            detection.inference_ms = elapsed_ms
            if result.annotated_image:
                detection.result_image.save(
                    f"result_{detection.pk}.jpg", result.annotated_image, save=False
                )
            detection.save()

            return redirect("detector:result", pk=detection.pk)
    else:
        form = ImageUploadForm()

    return render(
        request,
        "detector/index.html",
        {
            "form": form,
            "model_ready": model_available(),
            "weights_filename": settings.ML_WEIGHTS_FILENAME,
            "surf_best": _load_json("best.json"),
        },
    )


def result(request, pk):
    detection = get_object_or_404(Detection, pk=pk)
    return render(
        request,
        "detector/result.html",
        {
            "detection": detection,
            "model_ready": model_available(),
            "description": labels.description(detection.label),
            "advice": labels.advice(detection.label),
            "disclaimer": labels.DISCLAIMER,
        },
    )


def history(request):
    detections = Detection.objects.all()[:50]
    ok = Detection.objects.filter(error="")
    total = ok.count()
    acne_count = ok.filter(binary_label="acne").count()
    return render(
        request,
        "detector/history.html",
        {
            "detections": detections,
            "total": total,
            "acne_count": acne_count,
            "normal_count": total - acne_count,
            "failed_count": Detection.objects.count() - total,
        },
    )


@require_POST
def delete_detection(request, pk):
    detection = get_object_or_404(Detection, pk=pk)
    if detection.image:
        detection.image.delete(save=False)
    if detection.result_image:
        detection.result_image.delete(save=False)
    detection.delete()
    return redirect("detector:history")


@require_POST
def clear_history(request):
    for detection in Detection.objects.all():
        if detection.image:
            detection.image.delete(save=False)
        if detection.result_image:
            detection.result_image.delete(save=False)
    Detection.objects.all().delete()
    return redirect("detector:history")


def _load_json(name: str):
    path = Path(settings.ML_RESULTS_DIR) / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _build_scatter(grid, width=760, height=460):
    """Geometry for the train-vs-test accuracy scatter, rendered as inline SVG.

    Scaling the 72 configurations here keeps the template dumb: it only loops
    over already-positioned points, so the page ships no charting JavaScript.
    """
    if not grid or not grid.get("configs"):
        return None

    left, right, top, bottom = 62, 20, 22, 54
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_min, x_max = 65.0, 100.0
    y_min, y_max = 40.0, 90.0

    def px(value):
        return round(left + (value - x_min) / (x_max - x_min) * plot_w, 1)

    def py(value):
        return round(top + (y_max - value) / (y_max - y_min) * plot_h, 1)

    x_ticks = [
        {"x": px(value), "y": top + plot_h + 18, "label": str(value)}
        for value in (70, 80, 90, 100)
    ]
    y_ticks = [
        {"x": left - 10, "y": py(value), "label": str(value)}
        for value in (40, 50, 60, 70, 80, 90)
    ]

    best = grid.get("best") or {}
    # The feature set is part of the key. Without it, the journal and extension
    # runs that share an (interpolation, cellsize, kernel) both match the winner,
    # so the "Terbaik" ring landed on the journal point (67.21%) instead of the
    # winning extension point (86.89%).
    best_key = (
        (best.get("feature_set"), best.get("interpolation"), best.get("cellsize"),
         best.get("kernel"))
        if best
        else None
    )

    points = []
    for cfg in grid.get("configs", []):
        train = cfg.get("train_accuracy")
        test = cfg.get("test_accuracy")
        if train is None or test is None:
            continue
        cx, cy = px(float(train)), py(float(test))
        key = (cfg.get("feature_set"), cfg.get("interpolation"), cfg.get("cellsize"),
               cfg.get("kernel"))
        cellsize = cfg.get("cellsize")
        points.append(
            {
                "cx": cx,
                "cy": cy,
                "sx": round(cx - 4, 1),
                "sy": round(cy - 4, 1),
                "kernel": cfg.get("kernel"),
                "marker": "circle" if cfg.get("feature_set") == "journal" else "square",
                "is_best": key == best_key,
                "train": round(float(train), 2),
                "test": round(float(test), 2),
                "label": (
                    f"{str(cfg.get('interpolation', '')).capitalize()} "
                    f"\u00b7 {cellsize}\u00d7{cellsize} \u00b7 {cfg.get('kernel')}"
                ),
            }
        )

    points.sort(key=lambda point: point["is_best"])
    best_point = next((point for point in points if point["is_best"]), None)
    if best_point:
        best_point = {
            **best_point,
            "label_x": round(best_point["cx"] - 12, 1),
            "label_y": round(best_point["cy"] - 12, 1),
        }

    return {
        "width": width,
        "height": height,
        "left": left,
        "right": width - right,
        "top": top,
        "bottom": top + plot_h,
        "label_x": round(left + plot_w / 2, 1),
        "label_y": height - 8,
        "title_x": 16,
        "title_y": round(top + plot_h / 2, 1),
        "x_ticks": x_ticks,
        "y_ticks": y_ticks,
        "points": points,
        "best": best_point,
    }


KERNEL_LABELS = {"linear": "Linear", "polynomial": "Polynomial", "rbf": "RBF"}

FEATURE_SET_TITLES = {
    "journal": "Fitur jurnal \u2014 SURF + HOG",
    "extension": "Fitur + warna \u2014 SURF + HOG + 10 fitur warna",
}


def _build_accuracy_lines(grid, width=680, height=300):
    """Geometry for accuracy-vs-cellsize line charts, one panel per feature set.

    A line chart answers a different question than the scatter beside it: the
    scatter shows train/test spread across all 72 runs at once, while this shows
    the trend along one axis of the grid — how coarser HOG cells move the test
    accuracy, separately per kernel, which is the comparison a reader needs when
    picking a configuration.

    Each point averages the three resamplings (bicubic, bilinear, Lanczos3), so
    the line is the kernel's behaviour rather than one lucky interpolation; the
    min-max spread across those three is kept for the tooltip instead of drawn,
    because three shaded bands on one axis turn into mud.
    """
    if not grid or not grid.get("configs"):
        return []

    configs = grid["configs"]
    cellsizes = sorted({int(row["cellsize"]) for row in configs if row.get("cellsize")})
    if len(cellsizes) < 2:
        return []

    series_by_set = []
    for feature_set, title in FEATURE_SET_TITLES.items():
        series = []
        for kernel in KERNEL_LABELS:
            points = []
            for cellsize in cellsizes:
                values = [
                    float(row["test_accuracy"])
                    for row in configs
                    if row.get("feature_set") == feature_set
                    and row.get("kernel") == kernel
                    and int(row.get("cellsize", 0)) == cellsize
                    and row.get("test_accuracy") is not None
                ]
                if not values:
                    continue
                points.append(
                    {
                        "cellsize": cellsize,
                        "mean": sum(values) / len(values),
                        "lo": min(values),
                        "hi": max(values),
                        "runs": len(values),
                    }
                )
            if len(points) >= 2:
                series.append({"kernel": kernel, "label": KERNEL_LABELS[kernel], "points": points})
        if series:
            series_by_set.append((title, series))

    if not series_by_set:
        return []

    # One shared y-scale for both panels. They are read side by side, so a
    # steeper line has to mean a faster change, not a tighter axis; per-panel
    # autoscaling made the extension panel (65-90) look as dramatic as the
    # journal panel (35-85).
    all_means = [
        point["mean"] for _, series in series_by_set for line in series for point in line["points"]
    ]
    low, high = min(all_means), max(all_means)
    span = max(high - low, 1.0)
    y_min = max(0.0, math.floor((low - 0.15 * span) / 5.0) * 5.0)
    y_max = min(100.0, math.ceil((high + 0.15 * span) / 5.0) * 5.0)
    if y_max - y_min < 20:
        y_max = min(100.0, y_min + 20)
    step = 10.0

    left, right, top = 54, 18, 18
    plot_w = width - left - right
    plot_h = height - top - 46
    tick_values = []
    value = y_min
    while value <= y_max + 1e-9:
        tick_values.append(value)
        value += step

    panels = []
    for title, series in series_by_set:

        def px(index: int) -> float:
            return round(left + index / (len(cellsizes) - 1) * plot_w, 1)

        def py(value: float) -> float:
            return round(top + (y_max - value) / (y_max - y_min) * plot_h, 1)

        x_ticks = [
            {"x": px(index), "y": top + plot_h + 20, "label": f"{cellsize}\u00d7{cellsize}"}
            for index, cellsize in enumerate(cellsizes)
        ]
        y_ticks = [
            {"x": left - 10, "y": py(value), "label": f"{value:g}"}
            for value in tick_values
        ]

        best_point = None
        drawn = []
        for line in series:
            coords = [
                (px(cellsizes.index(point["cellsize"])), py(point["mean"]))
                for point in line["points"]
            ]
            path = "M " + " L ".join(f"{cx} {cy}" for cx, cy in coords)
            markers = [
                {
                    "cx": cx,
                    "cy": cy,
                    "mean": round(point["mean"], 2),
                    "lo": round(point["lo"], 2),
                    "hi": round(point["hi"], 2),
                    "runs": point["runs"],
                    "label": f"{line['label']} \u00b7 {point['cellsize']}\u00d7{point['cellsize']}"
                    + (f" \u00b7 {point['runs']} run" if point["runs"] > 1 else ""),
                }
                for (cx, cy), point in zip(coords, line["points"])
            ]
            drawn.append({"kernel": line["kernel"], "label": line["label"], "path": path, "points": markers})

            top_point = max(line["points"], key=lambda point: point["mean"])
            if best_point is None or top_point["mean"] > best_point["mean"]:
                best_cx = px(cellsizes.index(top_point["cellsize"]))
                best_cy = py(top_point["mean"])
                # Keep the callout inside the plot: it grows the other way when
                # the winning point sits near an edge.
                if best_cx <= left + 96:
                    anchor, label_x = "start", round(best_cx + 10, 1)
                elif best_cx >= (width - right) - 96:
                    anchor, label_x = "end", round(best_cx - 10, 1)
                else:
                    anchor, label_x = "middle", best_cx
                best_point = {
                    "mean": top_point["mean"],
                    "cellsize": top_point["cellsize"],
                    "kernel": line["kernel"],
                    "cx": best_cx,
                    "cy": best_cy,
                    "label_x": label_x,
                    "label_y": round(best_cy - 12, 1),
                    "anchor": anchor,
                    "label": f"Terbaik {KERNEL_LABELS[line['kernel']]} "
                    f"{top_point['cellsize']}\u00d7{top_point['cellsize']} "
                    f"\u2014 {top_point['mean']:.2f}%",
                }

        panels.append(
            {
                "title": title,
                "width": width,
                "height": height,
                "left": left,
                "right": width - right,
                "top": top,
                "bottom": top + plot_h,
                "x_label_x": round(left + plot_w / 2, 1),
                "x_label_y": height - 6,
                "y_label_x": 16,
                "y_label_y": round(top + plot_h / 2, 1),
                "x_ticks": x_ticks,
                "y_ticks": y_ticks,
                "series": drawn,
                "best": best_point,
            }
        )

    return panels


def _build_cv_strip(best, width=680, height=126):
    """Geometry for the per-fold CV strip plot, rendered as inline SVG.

    Five folds drawn on a single axis plus a mean line and a mean +/- std band:
    it shows how stable the score really is instead of one average number.
    """
    if not best:
        return None
    folds = best.get("cv_folds") or []
    if isinstance(folds, str):
        folds = folds.split()
    try:
        folds = [float(value) for value in folds]
    except (TypeError, ValueError):
        return None
    if not folds:
        return None

    mean = best.get("cv_mean")
    std = best.get("cv_std") or 0.0

    lo, hi = min(folds), max(folds)
    axis_min = math.floor(lo - 1)
    axis_max = math.ceil(hi + 1)
    if axis_max - axis_min < 4:
        axis_max = axis_min + 4

    left, right = 48, 20
    plot_w = width - left - right
    axis_y = height - 40

    def px(value):
        return round(left + (value - axis_min) / (axis_max - axis_min) * plot_w, 1)

    ticks = [
        {"x": px(value), "y1": axis_y, "y2": axis_y + 6, "label_y": axis_y + 20, "label": str(value)}
        for value in range(axis_min, axis_max + 1)
    ]

    offsets = (0, -8, 8, -8, 8)
    points = [
        {
            "x": px(value),
            "y": round(axis_y - 26 + offsets[index % len(offsets)], 1),
            "fold": index + 1,
            "value": round(value, 2),
        }
        for index, value in enumerate(folds)
    ]

    band = None
    mean_line = None
    if mean is not None:
        mean = float(mean)
        band = {
            "x": px(mean - std),
            "y": axis_y - 44,
            "w": round(px(mean + std) - px(mean - std), 1),
            "h": 36,
        }
        mean_line = {"x": px(mean), "y1": axis_y - 46, "y2": axis_y + 6, "label_y": axis_y - 52}

    return {
        "width": width,
        "height": height,
        "left": left,
        "right": width - right,
        "axis_y": axis_y,
        "label_x": round(left + plot_w / 2, 1),
        "label_y": height - 8,
        "ticks": ticks,
        "points": points,
        "band": band,
        "mean_line": mean_line,
    }


def about(request):
    """Product page: what AcneVision does, the method, and the reference journal."""
    best = _load_json("best.json") or {}
    grid = _load_json("grid.json") or {}
    return render(
        request,
        "detector/about.html",
        {
            "best": best,
            "configs": len(grid.get("configs", [])) or 72,
            "total_scans": Detection.objects.count(),
        },
    )


def research(request):
    """The experiment behind the model: similarity, grid, confusion matrix."""
    grid = _load_json("grid.json")
    best = _load_json("best.json")
    similarity = _load_json("similarity.json")

    stats_path = Path(settings.ML_TRAINING_DIR) / "data" / "dataset_stats.json"
    dataset_stats = None
    leakage_check = None
    if stats_path.is_file():
        try:
            raw_stats = json.loads(stats_path.read_text(encoding="utf-8"))
            leakage_check = raw_stats.get("leakage_check")
            dataset_stats = {}
            for key, entry in raw_stats["classes"].items():
                total_files = entry.get("files")
                if total_files is None:
                    total_files = entry.get("train_files", 0) + entry.get("test_files", 0)
                dataset_stats[key] = {
                    **entry,
                    "display_name": labels.DISPLAY_NAMES.get(key, key),
                    "total_files": total_files,
                }
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            dataset_stats = None
            leakage_check = None

    def pivot(feature_set: str) -> list[dict]:
        if not grid:
            return []
        winner = grid.get("journal_best") if feature_set == "journal" else grid.get("best")
        winner_key = (
            (winner["interpolation"], winner["cellsize"], winner["kernel"])
            if winner
            else None
        )
        rows: dict[tuple[str, int], dict] = {}
        for row in grid["configs"]:
            if row["feature_set"] != feature_set:
                continue
            key = (row["interpolation"], row["cellsize"])
            is_best = (
                winner_key is not None
                and (row["interpolation"], row["cellsize"], row["kernel"]) == winner_key
            )
            rows.setdefault(key, {})[row["kernel"]] = {**row, "is_best": is_best}
        out = []
        for (interpolation, cellsize), kernels in sorted(rows.items()):
            out.append(
                {
                    "interpolation": interpolation,
                    "cellsize": cellsize,
                    "kernels": [
                        kernels.get("linear"),
                        kernels.get("polynomial"),
                        kernels.get("rbf"),
                    ],
                }
            )
        return out

    class_headers = [labels.DISPLAY_NAMES[c] for c in labels.CLASSES]

    matrix = []
    per_class = []
    if best:
        for index, row in enumerate(best["confusion_matrix"]):
            matrix.append(
                {
                    "name": class_headers[index],
                    "cells": [
                        {"value": value, "is_diagonal": i == index}
                        for i, value in enumerate(row)
                    ],
                }
            )
        per_class = [
            (labels.DISPLAY_NAMES[label], stats)
            for label, stats in best.get("per_class", {}).items()
        ]

    return render(
        request,
        "detector/research.html",
        {
            "grid": grid,
            "best": best,
            "similarity": similarity,
            "table_journal": pivot("journal"),
            "table_extension": pivot("extension"),
            "scatter": _build_scatter(grid),
            "accuracy_lines": _build_accuracy_lines(grid),
            "cv_strip": _build_cv_strip(best),
            "matrix": matrix,
            "per_class": per_class,
            "dataset_stats": dataset_stats,
            "leakage_check": leakage_check,
            "classes": labels.CLASSES,
            "class_headers": class_headers,
            "display_names": labels.DISPLAY_NAMES,
            "model_ready": model_available(),
        },
    )
