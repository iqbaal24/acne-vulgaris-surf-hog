"""Template context shared by every page: which classifier is serving.

The site header used to hardcode "MobileNetV2 · SVM", which becomes a false
claim the moment the app runs on the SURF + HOG bundle. Deriving it here means
one source of truth for every page, including the ones that do not pass their
own context (history, result).
"""

from django.conf import settings

CNN_BUNDLE = "svm_cnn.joblib"
SURF_BUNDLE = "svm_surf_hog.joblib"

BACKEND_NAMES = {
    CNN_BUNDLE: "MobileNetV2 · SVM",
    SURF_BUNDLE: "SURF · HOG · SVM",
}


def backend(request):
    filename = settings.ML_WEIGHTS_FILENAME
    return {
        "is_cnn_backend": filename == CNN_BUNDLE,
        "backend_name": BACKEND_NAMES.get(filename, "model klasifikasi"),
    }
