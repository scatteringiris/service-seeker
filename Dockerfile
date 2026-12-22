# syntax=docker/dockerfile:1

FROM python:3.12-slim AS base

# Set INSTALL_BROWSER=false for a smaller Voice + Email-only image (skips Playwright Chromium).
ARG INSTALL_BROWSER=true

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
    PATH="/app/.venv/bin:$PATH"

# Install minimal runtime deps (ca-certificates, poppler-utils for pdftotext PDF extraction)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Install uv from official image for fast, deterministic lockfile builds
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /app

# Install Python dependencies first for better Docker layer caching
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy application source and install the package
COPY src ./src
RUN uv sync --frozen --no-dev

# Optionally install Playwright Chromium + OS deps + Xvfb/noVNC for Webchat/Portal handoffs
RUN if [ "$INSTALL_BROWSER" = "true" ]; then \
        apt-get update && apt-get install -y --no-install-recommends \
            libatomic1 xvfb x11vnc novnc websockify openssh-client \
        && rm -rf /var/lib/apt/lists/* && \
        mkdir -p "$PLAYWRIGHT_BROWSERS_PATH" && \
        playwright install --with-deps chromium && \
        chmod -R a+rX "$PLAYWRIGHT_BROWSERS_PATH"; \
    fi

# Create non-root runtime user and persistent data/config/inbox directories
RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin appuser && \
    mkdir -p /data/recordings /data/case_attachments /config /inbox && \
    chown -R appuser:appuser /app /data /config /inbox

USER appuser

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=3)" || exit 1

ENTRYPOINT ["unhold"]
CMD ["--transport", "http", "--host", "0.0.0.0", "--port", "8765"]
