FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.6 /uv /uvx /bin/
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

COPY yandex_gateway ./yandex_gateway
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8080
CMD ["uvicorn", "yandex_gateway.app:app", "--host", "0.0.0.0", "--port", "8080"]
