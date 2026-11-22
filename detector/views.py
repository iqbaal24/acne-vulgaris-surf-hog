import time

from django.shortcuts import get_object_or_404, redirect, render

from ml.inference import model_available, predict

from .forms import ImageUploadForm
from .models import Detection


def index(request):
    if request.method == "POST":
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            detection = Detection(image=form.cleaned_data["image"])
            detection.save()

            started = time.perf_counter()
            result = predict(detection.image.path)
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            detection.detections = result.detections
            detection.lesion_count = len(result.detections)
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
        {"form": form, "model_ready": model_available()},
    )


def result(request, pk):
    detection = get_object_or_404(Detection, pk=pk)
    return render(
        request,
        "detector/result.html",
        {"detection": detection, "model_ready": model_available()},
    )


def history(request):
    detections = Detection.objects.all()[:50]
    return render(request, "detector/history.html", {"detections": detections})
