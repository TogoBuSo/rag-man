FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY apps ./apps
COPY config ./config
COPY manage.py ./
COPY docker/entrypoint.sh /app/docker/entrypoint.sh

RUN pip install --no-cache-dir . \
    && chmod +x /app/docker/entrypoint.sh \
    && useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /app/staticfiles /tmp/rag_man_uploads \
    && chown -R appuser:appuser /app /tmp/rag_man_uploads

USER appuser

EXPOSE 8085

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["uvicorn", "config.asgi:application", "--host", "0.0.0.0", "--port", "8085", "--workers", "2", "--proxy-headers", "--forwarded-allow-ips", "*"]
