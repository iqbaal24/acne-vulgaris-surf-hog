import json
import time
from pathlib import Path

from django.conf import settings
from django.shortcuts import get_object_or_404, redirect, render

from ml import labels
from ml.inference import model_available, predict

from .forms import ImageUploadForm
from .models import Detection


def index(request):
    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            detection = Detection(image=form.cleaned_data["image"])
            detection.mode = form.cleaned_data["mode"]
            detection.save()

            started = time.perf_counter()
            result = predict(detection.image.path, mode=detection.mode)
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            detection.label = result.label
            detection.confidence = result.confidence
            detection.probabilities = result.probabilities
            detection.binary_label = result.binary_label
            detection.binary_confidence = result.binary_confidence
            detection.roi = result.roi or []
            detection.regions = result.regions or []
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
            "recent": Detection.objects.all()[:3],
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
    total = Detection.objects.count()
    acne_count = Detection.objects.filter(binary_label="acne").count()
    return render(
        request,
        "detector/history.html",
        {
            "detections": detections,
            "total": total,
            "acne_count": acne_count,
            "normal_count": total - acne_count,
        },
    )


def _load_json(name: str):
    path = Path(settings.ML_RESULTS_DIR) / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def research(request):
    """The experiment behind the model: similarity, grid, confusion matrix."""
    grid = _load_json("grid.json")
    best = _load_json("best.json")
    similarity = _load_json("similarity.json")
    cnn = _load_json("cnn.json")

    stats_path = Path(settings.ML_TRAINING_DIR) / "data" / "dataset_stats.json"
    dataset_stats = None
    if stats_path.is_file():
        try:
            dataset_stats = json.loads(stats_path.read_text(encoding="utf-8"))["classes"]
        except (OSError, json.JSONDecodeError, KeyError):
            dataset_stats = None

    def pivot(feature_set: str) -> list[dict]:
        if not grid:
            return []
        rows: dict[tuple[str, int], dict] = {}
        for row in grid["configs"]:
            if row["feature_set"] != feature_set:
                continue
            key = (row["interpolation"], row["cellsize"])
            rows.setdefault(key, {})[row["kernel"]] = row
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

    matrix = []
    per_class = []
    if best:
        names = [labels.DISPLAY_NAMES[c] for c in labels.CLASSES]
        for index, row in enumerate(best["confusion_matrix"]):
            matrix.append(
                {
                    "name": names[index],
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

    cnn_matrix = []
    if cnn and cnn.get("best"):
        names = [labels.DISPLAY_NAMES[c] for c in labels.CLASSES]
        for index, row in enumerate(cnn["best"]["confusion_matrix"]):
            cnn_matrix.append(
                {
                    "name": names[index],
                    "cells": [
                        {"value": value, "is_diagonal": i == index}
                        for i, value in enumerate(row)
                    ],
                }
            )

    return render(
        request,
        "detector/research.html",
        {
            "grid": grid,
            "best": best,
            "similarity": similarity,
            "table_journal": pivot("journal"),
            "table_extension": pivot("extension"),
            "matrix": matrix,
            "per_class": per_class,
            "cnn": cnn,
            "cnn_matrix": cnn_matrix,
            "dataset_stats": dataset_stats,
            "classes": labels.CLASSES,
            "display_names": labels.DISPLAY_NAMES,
            "model_ready": model_available(),
        },
    )
