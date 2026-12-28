FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp

COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --disable-pip-version-check \
    --root-user-action=ignore -r /tmp/requirements.lock

WORKDIR /workspace

# Default to an unprivileged user; compose.yaml overrides it with the host IDs.
USER 1000:1000

CMD ["pytest"]
