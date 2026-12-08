#!/bin/sh
# Container entrypoint: prepare the schema, collect static files, hand off to
# gunicorn. Everything here is idempotent so a restart is always safe.
set -e

PORT="${PORT:-7860}"

python manage.py migrate --noinput
python manage.py collectstatic --noinput >/dev/null

# One worker: each worker builds its own copy of the ONNX sessions (~250 MB
# peak), and the free tiers do not have room for two. Threads let a slow
# inference run alongside a static request instead of queueing behind it.
exec gunicorn config.wsgi:application \
    --bind "0.0.0.0:${PORT}" \
    --workers "${WEB_CONCURRENCY:-1}" \
    --threads "${WEB_THREADS:-4}" \
    --timeout "${WEB_TIMEOUT:-180}" \
    --graceful-timeout 30 \
    --access-logfile - \
    --error-logfile -