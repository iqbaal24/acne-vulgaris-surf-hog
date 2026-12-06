"""
Django settings for the PCVK acne detection project.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def env_bool(name, default=False):
    return os.environ.get(name, str(default)).lower() in ("1", "true", "yes", "on")


# SECURITY WARNING: keep the secret key used in production secret!
SECRET_KEY = os.environ.get(
    "DJANGO_SECRET_KEY",
    "django-insecure-dev-only-change-me-before-deploying-anywhere",
)

DEBUG = env_bool("DJANGO_DEBUG", True)

ALLOWED_HOSTS = [
    h.strip()
    for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1,[::1]").split(",")
    if h.strip()
]

# Django's test client sends Host: testserver.
if "testserver" not in ALLOWED_HOSTS:
    ALLOWED_HOSTS.append("testserver")


# Application definition

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "detector",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

# In debug, load templates from disk on every request so edits show up on
# refresh. Django 5.2 defaults to the cached loader, which needs a restart.
_TEMPLATE_LOADERS = [
    "django.template.loaders.filesystem.Loader",
    "django.template.loaders.app_directories.Loader",
]

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        # APP_DIRS cannot be combined with an explicit "loaders" list; the
        # app_directories loader below covers detector/templates.
        "APP_DIRS": False,
        "OPTIONS": {
            "loaders": (
                _TEMPLATE_LOADERS
                if DEBUG
                else [("django.template.loaders.cached.Loader", _TEMPLATE_LOADERS)]
            ),
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
                "detector.context.backend",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"


# Database

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}


# Password validation

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]


# Internationalization

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Jakarta"
USE_I18N = True
USE_TZ = True


# Static and media files

STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"

MEDIA_URL = "media/"
MEDIA_ROOT = BASE_DIR / "media"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"


# Upload limits. The form validates the same value, so the two never disagree.

MAX_UPLOAD_SIZE_MB = int(os.environ.get("MAX_UPLOAD_SIZE_MB", "5"))
DATA_UPLOAD_MAX_MEMORY_SIZE = MAX_UPLOAD_SIZE_MB * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = MAX_UPLOAD_SIZE_MB * 1024 * 1024


# Model bundle and experiment artefacts.
#
# The bundle is a joblib file holding the StandardScaler, the SVC and the
# winning configuration; it is produced by ml_training/train_svm.py and kept out
# of git (see .gitignore). ML_RESULTS_DIR points at the JSON metrics the
# "Penelitian" page renders.

ML_WEIGHTS_DIR = BASE_DIR / "ml" / "weights"
# The served backend: "cnn" (MobileNetV2 + SVM, 90.16% test) or "surf_hog"
# (journal reproduction, 80.33% test). The CNN bundle wins on this dataset.
ML_WEIGHTS_FILENAME = os.environ.get("ML_WEIGHTS_FILENAME", "svm_cnn.joblib")
ML_RESULTS_DIR = BASE_DIR / "ml_training" / "results"
ML_TRAINING_DIR = BASE_DIR / "ml_training"

# Class-activation overlay: linear probe over MobileNetV2 conv features, plus the
# copy of the backbone that exposes the 7x7x1280 map.
ML_CAM_BUNDLE = BASE_DIR / "ml" / "weights" / "svm_cam.joblib"
ML_CAM_CONV_MODEL = BASE_DIR / "ml" / "weights" / "mobilenetv2-conv.onnx"

# Lesion detector: YOLOv8 exported to ONNX by ml_training/train_yolo.py, plus a
# JSON sidecar carrying the export size and class names. Served through ONNX
# Runtime, so the web process needs neither torch nor ultralytics. When this file
# is missing the app falls back to the heuristic redness detector.
ML_YOLO_MODEL = BASE_DIR / "ml" / "weights" / "yolo_lesions.onnx"
