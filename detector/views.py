import json
import logging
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
