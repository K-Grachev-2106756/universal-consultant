import json

import httpx
import pytest

from agent_api.errors import PromptError
from agent_api.gateway import HttpGateway


def test_completion_posts_messages_without_tools() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"text": " новый ", "model_version": "v"})

    gateway = HttpGateway("http://gateway", httpx.Client(transport=httpx.MockTransport(handler)))
    messages = [{"role": "user", "text": "привет"}]

    assert gateway.complete(messages, temperature=0, max_tokens=4000) == " новый "
    assert seen["url"] == "http://gateway/v1/completions"
    assert seen["body"] == {
        "messages": messages,
        "temperature": 0,
        "max_tokens": 4000,
    }


def test_completion_error_is_a_prompt_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"detail": "Yandex AI Studio недоступен."})

    gateway = HttpGateway("http://gateway", httpx.Client(transport=httpx.MockTransport(handler)))

    with pytest.raises(PromptError, match="недоступен"):
        gateway.complete([{"role": "user", "text": "привет"}], temperature=0, max_tokens=4000)


def test_tool_completion_posts_limit_and_keeps_an_error() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        if seen.get("failed"):
            return httpx.Response(400, json={"detail": "Yandex AI Studio недоступен."})
        seen["failed"] = True
        return httpx.Response(200, json={"text": "ответ", "tool_calls": [], "model_version": "v"})

    gateway = HttpGateway("http://gateway", httpx.Client(transport=httpx.MockTransport(handler)))
    messages = [{"role": "system", "text": "роль"}, {"role": "user", "text": "привет"}]
    tools = [{"function": {"name": "end_dialog", "description": "конец", "parameters": {}}}]

    result = gateway.tool_complete(messages, tools, temperature=0, max_tokens=2000)

    assert result == {"text": "ответ", "tool_calls": []}
    assert seen["url"] == "http://gateway/v1/tool-completions"
    assert seen["body"] == {
        "messages": messages,
        "tools": tools,
        "temperature": 0,
        "max_tokens": 2000,
    }
    with pytest.raises(PromptError, match="недоступен"):
        gateway.tool_complete(messages, tools, temperature=0, max_tokens=2000)
