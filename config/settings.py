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

# Free hosts terminate TLS in front of the app, so the request reaches gunicorn
# as plain HTTP with X-Forwarded-Proto: https. Django must be told to trust that
# header, otherwise request.is_secure() is False and CSRF checks fail.
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

# Cookies only travel over HTTPS once DEBUG is off. Every supported host
# terminates TLS, so this is safe there. SECURE_SSL_REDIRECT is deliberately
# NOT enabled: the platform health check reaches the container over
# http://127.0.0.1 and a 301 there would mark the service unhealthy.
SESSION_COOKIE_SECURE = not DEBUG
CSRF_COOKIE_SECURE = not DEBUG
SECURE_HSTS_SECONDS = 31536000 if not DEBUG else 0
SECURE_HSTS_INCLUDE_SUBDOMAINS = False
SECURE_HSTS_PRELOAD = False

# Defaults cover the hostnames the free platforms hand out; override with
# DJANGO_ALLOWED_HOSTS when deploying to a real domain.
ALLOWED_HOSTS = [
    h.strip()
    for h in os.environ.get(
        "DJANGO_ALLOWED_HOSTS",
        "localhost,127.0.0.1,[::1],.hf.space,.onrender.com,.koyeb.app,.fly.dev",
    ).split(",")
    if h.strip()
]

# Django 4+ requires scheme-qualified origins for CSRF over HTTPS. The wildcard
# subdomain form covers the random <owner>-<space>.hf.space hostnames.
CSRF_TRUSTED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "DJANGO_CSRF_TRUSTED_ORIGINS",
        "https://*.hf.space,https://*.onrender.com,https://*.koyeb.app,https://*.fly.dev",
    ).split(",")
    if o.strip()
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
    # WhiteNoise answers static-file requests before the view layer wakes up.
    "whitenoise.middleware.WhiteNoiseMiddleware",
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
        # DJANGO_DATABASE_PATH lets a host with a persistent volume keep the
        # scan history across restarts. Free containers have no volume, so the
        # default file is recreated empty on every redeploy; that is expected.
        "NAME": os.environ.get("DJANGO_DATABASE_PATH", BASE_DIR / "db.sqlite3"),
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

# Compressed (not manifest) storage: manifest hashing raises on a missing
# reference, and this app ships a handful of hand-written assets. Compressed
# just pre-gzips them for WhiteNoise.
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedStaticFilesStorage"},
}
WHITENOISE_MAX_AGE = 60 * 60 * 24 * 7

MEDIA_URL = "media/"
# Overridable so a host with a mounted disk can point uploads at it.
MEDIA_ROOT = Path(os.environ.get("DJANGO_MEDIA_ROOT", BASE_DIR / "media"))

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
# Classical ML pipeline from the journal: SURF + HOG + colour + SVM.
ML_WEIGHTS_FILENAME = os.environ.get("ML_WEIGHTS_FILENAME", "svm_surf_hog.joblib")
ML_RESULTS_DIR = BASE_DIR / "ml_training" / "results"
ML_TRAINING_DIR = BASE_DIR / "ml_training"
