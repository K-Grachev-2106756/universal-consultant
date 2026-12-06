"""HTTP-шлюз. Живость и размерность не ходят в Yandex AI Studio."""

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from yandex_gateway.access_log import configure_logging, install_access_log
from yandex_gateway.client import (
    PROVIDER_ORIGIN,
    CompletionResult,
    EmbeddingResult,
    GatewayError,
    ToolCompletionResult,
    YandexClient,
)
from yandex_gateway.config import Settings


class EmbedRequest(BaseModel):
    text: str
    kind: str


class MessageIn(BaseModel):
    role: str
    text: str


class CompletionRequest(BaseModel):
    messages: list[MessageIn]
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning_mode: str | None = None


class FunctionIn(BaseModel):
    name: str
    description: str = ""
    parameters: dict


class ToolIn(BaseModel):
    function: FunctionIn


class ToolCallIn(BaseModel):
    name: str
    arguments: dict


class ToolResultIn(BaseModel):
    name: str
    content: str


class ToolMessageIn(BaseModel):
    role: str
    text: str | None = None
    tool_calls: list[ToolCallIn] | None = None
    tool_results: list[ToolResultIn] | None = None


class ToolCompletionRequest(BaseModel):
    messages: list[ToolMessageIn]
    tools: list[ToolIn]
    temperature: float | None = None
    max_tokens: int | None = None
    reasoning_mode: str | None = None


def create_app(
    settings: Settings | None = None,
    transport: httpx.BaseTransport | None = None,
) -> FastAPI:
    resolved = settings if settings is not None else Settings.from_env()
    http = httpx.Client(base_url=PROVIDER_ORIGIN, timeout=60, transport=transport)
    yandex = YandexClient(resolved, http)
    app = FastAPI(title="Yandex gateway")
    install_access_log(app)
    app.state.yandex = yandex

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/embedding-dimension")
    def embedding_dimension() -> dict[str, int]:
        return {"dimension": yandex.dimension}

    @app.post("/v1/embeddings", response_model=EmbeddingResult)
    def embeddings(body: EmbedRequest) -> EmbeddingResult:
        return _call(yandex.embed, body.text, body.kind)

    @app.post("/v1/completions", response_model=CompletionResult)
    def completions(body: CompletionRequest) -> CompletionResult:
        messages = [{"role": item.role, "text": item.text} for item in body.messages]
        return _call(
            yandex.complete,
            messages,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            reasoning_mode=body.reasoning_mode,
        )

    @app.post("/v1/tool-completions", response_model=ToolCompletionResult)
    def tool_completions(body: ToolCompletionRequest) -> ToolCompletionResult:
        return _call(
            yandex.complete_with_tools,
            [_tool_message(item) for item in body.messages],
            [_tool(item) for item in body.tools],
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            reasoning_mode=body.reasoning_mode,
        )

    return app


def _tool(item: ToolIn) -> dict[str, object]:
    return {"function": item.function.model_dump()}


def _tool_message(item: ToolMessageIn) -> dict[str, object]:
    message: dict[str, object] = {"role": item.role}
    if item.text is not None:
        message["text"] = item.text
    if item.tool_calls is not None:
        message["tool_calls"] = [call.model_dump() for call in item.tool_calls]
    if item.tool_results is not None:
        message["tool_results"] = [result.model_dump() for result in item.tool_results]
    return message


def _call(func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except GatewayError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


configure_logging()
app = create_app()
