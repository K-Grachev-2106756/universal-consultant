import hashlib
from types import SimpleNamespace

from agent_api.errors import CollectionError, PromptError


class FakeGateway:
    def __init__(self, dimension: int = 256) -> None:
        self.dimension = dimension
        self.fail = False
        self.fail_completion = False
        self.completion_text = "исправленный промпт"
        self.completions: list[dict[str, object]] = []
        self.tool_completions: list[dict[str, object]] = []
        self.tool_replies: list[dict[str, object]] = []
        self.kinds: list[str] = []

    def embedding_dimension(self) -> int:
        return self.dimension

    def embed_document(self, text: str) -> list[float]:
        self.kinds.append("doc")
        if self.fail:
            raise CollectionError("эмбеддинг отклонён")
        return _vector(text, self.dimension)

    def embed_query(self, text: str) -> list[float]:
        self.kinds.append("query")
        return _vector("query:" + text, self.dimension)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        reasoning_mode: str | None = None,
    ) -> str:
        self.kinds.append("completion")
        self.completions.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reasoning_mode": reasoning_mode,
            }
        )
        if self.fail_completion:
            raise PromptError("генерация отклонена")
        return self.completion_text

    def tool_complete(
        self,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]],
        *,
        temperature: float,
        max_tokens: int,
        reasoning_mode: str | None = None,
    ) -> dict[str, object]:
        self.kinds.append("tool-completion")
        self.tool_completions.append(
            {
                "messages": messages,
                "tools": tools,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "reasoning_mode": reasoning_mode,
            }
        )
        if self.fail_completion:
            raise PromptError("генерация отклонена")
        if self.tool_replies:
            reply = self.tool_replies.pop(0)
            return {
                "text": str(reply.get("text", "")),
                "tool_calls": list(reply.get("tool_calls", [])),
            }
        return {"text": self.completion_text, "tool_calls": []}


def _vector(text: str, size: int) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest()
    values = [byte / 255 for byte in digest]
    repeated = (values * ((size // len(values)) + 1))[:size]
    return repeated


class OrderedQdrant:
    """Возвращает точки в своём порядке, даже если оценка растёт."""

    def __init__(self) -> None:
        self.points = [
            SimpleNamespace(score=0.1, payload=_payload("near.txt", "ближе-по-метрике")),
            SimpleNamespace(score=9.0, payload=_payload("far.txt", "дальше-по-метрике")),
        ]

    def collection_exists(self, name: str) -> bool:
        return name == "hotel"

    def query_points(self, **kwargs):
        assert kwargs["limit"] == 200
        return SimpleNamespace(points=self.points)

    def scroll(self, **kwargs):
        wanted = {item.key: item.match.value for item in kwargs["scroll_filter"].must}
        matched = [
            point
            for point in self.points
            if point.payload["document_name"] == wanted["document_name"]
            and point.payload["chunk_index"] == wanted["chunk_index"]
        ]
        return matched[: kwargs.get("limit", 1)], None


def _payload(document_name: str, parent_text: str) -> dict[str, object]:
    return {
        "text": "chunk",
        "document_name": document_name,
        "chunk_index": 0,
        "token_count": 1,
        "parent_text": parent_text,
    }
