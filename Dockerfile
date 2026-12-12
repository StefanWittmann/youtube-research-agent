# Backend des YouTube-Research-Agent. Das Modell läuft nicht im Container, sondern auf dem Mac
# (Splash oder ein anderer OpenAI-kompatibler Server); erreichbar über host.docker.internal.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    YTAGENT_DATA_DIR=/data

WORKDIR /app

# Erst nur die Abhängigkeiten: Diese Schicht bleibt im Cache, solange sich uv.lock nicht ändert.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY ytagent ./ytagent
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 agent && mkdir -p /data && chown agent /data
USER agent

EXPOSE 8100

# 503 gibt /health nur, wenn die Ablage nicht benutzbar ist; ein abgeschaltetes Modell macht den Container nicht krank.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/health', timeout=4)"

# Auf 0.0.0.0 startet das Backend nur mit YTAGENT_API_KEY (cli.serve_guard).
CMD ["ytagent", "serve", "--host", "0.0.0.0", "--port", "8100"]
