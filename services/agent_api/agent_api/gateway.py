"""Клиент шлюза: эмбеддинги и генерация текста."""

import httpx

from agent_api.errors import CollectionError, PromptError


class HttpGateway:
    def __init__(self, base_url: str, http: httpx.Client | None = None) -> None:
        self._base = base_url.rstrip("/")
        self._http = http or httpx.Client(timeout=120)

    def embedding_dimension(self) -> int:
        response = self._http.get(f"{self._base}/v1/embedding-dimension")
        self._raise_for_status(response)
        return int(response.json()["dimension"])

    def embed_document(self, text: str) -> list[float]:
        return self._embed(text, "doc")

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text, "query")

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        reasoning_mode: str | None = None,
    ) -> str:
        response = self._http.post(
            f"{self._base}/v1/completions",
            json=_generation_body(messages, temperature, max_tokens, reasoning_mode),
        )
        self._raise_for_prompt(response)
        body = response.json()
        text = body.get("text") if isinstance(body, dict) else None
        if not isinstance(text, str):
            raise PromptError("Провайдер не вернул окончательный ответ.")
        return text

    def tool_complete(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
        *,
        temperature: float,
        max_tokens: int,
        reasoning_mode: str | None = None,
    ) -> dict[str, object]:
        response = self._http.post(
            f"{self._base}/v1/tool-completions",
            json={
                **_generation_body(messages, temperature, max_tokens, reasoning_mode),
                "tools": tools,
            },
        )
        self._raise_for_prompt(response)
        body = response.json()
        text = body.get("text") if isinstance(body, dict) else None
        calls = body.get("tool_calls") if isinstance(body, dict) else None
        if not isinstance(text, str) or not isinstance(calls, list) or (not text and not calls):
            raise PromptError("Провайдер не вернул окончательный ответ.")
        return {"text": text, "tool_calls": calls}

    def _embed(self, text: str, kind: str) -> list[float]:
        response = self._http.post(
            f"{self._base}/v1/embeddings",
            json={"text": text, "kind": kind},
        )
        self._raise_for_status(response)
        return [float(value) for value in response.json()["embedding"]]

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        detail = "Шлюз эмбеддингов вернул ошибку."
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and isinstance(body.get("detail"), str):
            detail = body["detail"]
        raise CollectionError(detail)

    def _raise_for_prompt(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        detail = "Шлюз генерации вернул ошибку."
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and isinstance(body.get("detail"), str):
            detail = body["detail"]
        raise PromptError(detail)


def _generation_body(
    messages: list[dict[str, object]],
    temperature: float,
    max_tokens: int,
    reasoning_mode: str | None,
) -> dict[str, object]:
    body: dict[str, object] = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_mode:
        body["reasoning_mode"] = reasoning_mode
    return body
