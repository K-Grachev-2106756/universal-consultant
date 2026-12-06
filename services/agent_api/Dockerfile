FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.6 /uv /uvx /bin/
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

COPY agent_api ./agent_api
RUN uv sync --frozen --no-dev

# Только tokenizer.json GigaChat 3 Ultra этой ревизии, без весов модели.
ARG TOKENIZER_REVISION=e9f2879959b171f04ddd917d1f02f6ca592877fd
ARG TOKENIZER_SHA256=3fdb3c045850a565109244ef3b89475cc2582769417647a41c46da14a3782aa5
ENV TOKENIZER_REVISION=${TOKENIZER_REVISION}
ENV TOKENIZER_SHA256=${TOKENIZER_SHA256}
ENV HF_HOME=/opt/hf
ENV PATH="/app/.venv/bin:$PATH"
RUN python -c "from agent_api.chunking import GigaChatTokenCounter; GigaChatTokenCounter()"
ENV HF_HUB_OFFLINE=1

EXPOSE 8080
CMD ["uvicorn", "agent_api.app:create_production_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
