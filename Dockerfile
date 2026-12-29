FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=0
# The packages change less often than the code, so Docker can reuse this layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY src src
RUN uv sync --frozen --no-dev --no-cache && useradd --uid 1000 app && mkdir -p data/service && chown app data/service
USER app
ENV PATH=/app/.venv/bin:$PATH
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/health')"
CMD ["uvicorn", "support_assistant.service:app", "--host", "127.0.0.1", "--port", "8080"]
