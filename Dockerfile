# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    GRADIO_SERVER_NAME="0.0.0.0" \
    GRADIO_SERVER_PORT="7860" \
    GRADIO_TEMP_DIR="/tmp/gradio" \
    FITNESS_DB_PATH="/home/user/data/fitness.db" \
    HOME="/home/user" \
    PATH="/app/.venv/bin:/home/user/.local/bin:$PATH"

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
  && rm -rf /var/lib/apt/lists/*

# Non-root UID 1000 user (required for Hugging Face Spaces Docker)
RUN useradd -m -u 1000 user \
  && mkdir -p /app /home/user/data /tmp/gradio \
  && chown -R user:user /app /home/user /tmp/gradio

RUN python -m pip install --no-cache-dir --upgrade pip uv

WORKDIR /app
USER user

# Install Python dependencies
COPY --chown=user:user pyproject.toml uv.lock* ./
RUN uv sync --frozen || uv sync

# Copy application source and exercise visuals
COPY --chown=user:user . .

EXPOSE 7860

CMD ["/app/.venv/bin/python", "src/app.py"]
