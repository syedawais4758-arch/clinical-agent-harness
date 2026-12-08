# uv-based image: dependencies come from uv.lock (CPU torch index pinned in pyproject),
# installed in a layer that is cached until the lockfile changes.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 PYTHONUNBUFFERED=1 HF_HOME=/models
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --extra claude
COPY README.md ./
COPY src ./src
RUN uv sync --frozen --extra claude \
 && useradd -m app && mkdir -p /models /srv/artifacts && chown -R app /srv /models
ENV PATH="/srv/.venv/bin:$PATH"
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "harness.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
