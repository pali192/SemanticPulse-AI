FROM python:3.12.12-slim-bookworm
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH=/opt/venv/bin:$PATH \
    HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.13
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --extra model --extra llm --no-cache
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable --extra model --extra llm --no-cache \
    && groupadd --gid 10001 semanticpulse \
    && useradd --uid 10001 --gid 10001 --create-home semanticpulse \
    && install -d -o 10001 -g 10001 /app/.cache/models /app/artifacts
COPY datasets/sample/ datasets/sample/
USER 10001:10001
EXPOSE 8000
CMD ["semanticpulse", "serve"]
