import json
import logging

import httpx
import pytest

from yandex_gateway.client import GatewayError, YandexClient
from yandex_gateway.config import Settings

API_KEY = "super-secret-key"
FOLDER = "b1gfolder"


def _settings(**overrides) -> Settings:
    values = {
        "folder_id": FOLDER,
        "api_key": API_KEY,
        "iam_token": None,
        "completion_model": "yandexgpt",
        "completion_version": "latest",
        "embedding_dim": None,
    }
    values.update(overrides)
    return Settings(**values)


class RecordingTransport(httpx.BaseTransport):
    def __init__(self, response: httpx.Response) -> None:
        self.response = response
        self.requests: list[httpx.Request] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response


def _client(settings: Settings, transport: httpx.BaseTransport) -> YandexClient:
    http = httpx.Client(base_url="https://ai.api.cloud.yandex.net", transport=transport)
    return YandexClient(settings, http)


def _embedding_response(size: int = 256) -> httpx.Response:
    return httpx.Response(
        200,
        json={"embedding": [0.1] * size, "numTokens": "4", "modelVersion": "emb-1"},
    )


def test_document_and_query_use_different_models() -> None:
    transport = RecordingTransport(_embedding_response())
    client = _client(_settings(), transport)

    document = client.embed("текст документа", "doc")
    query = client.embed("текст запроса", "query")

    assert document.dimension == 256
    assert document.num_tokens == 4
    assert query.model_version == "emb-1"
    bodies = [json.loads(request.content) for request in transport.requests]
    assert bodies[0]["modelUri"] == f"emb://{FOLDER}/text-search-doc/latest"
    assert bodies[1]["modelUri"] == f"emb://{FOLDER}/text-search-query/latest"
    assert "dim" not in bodies[0]
    assert "dim" not in bodies[1]
    assert transport.requests[0].headers["authorization"] == f"Api-Key {API_KEY}"
    assert transport.requests[0].headers["x-folder-id"] == FOLDER


def test_configured_dimension_is_sent_for_both_kinds() -> None:
    transport = RecordingTransport(_embedding_response(size=8))
    client = _client(_settings(embedding_dim=8), transport)

    assert client.embed("документ", "doc").dimension == 8
    assert client.embed("запрос", "query").dimension == 8
    bodies = [json.loads(request.content) for request in transport.requests]
    assert bodies[0]["dim"] == "8"
    assert bodies[1]["dim"] == "8"


def test_empty_text_and_unknown_kind_do_not_call_provider() -> None:
    transport = RecordingTransport(_embedding_response())
    client = _client(_settings(), transport)

    with pytest.raises(GatewayError, match="пустой"):
        client.embed("   ", "doc")
    with pytest.raises(GatewayError, match="doc или query"):
        client.embed("текст", "passage")

    assert transport.requests == []


def test_auth_error_does_not_echo_the_key() -> None:
    transport = RecordingTransport(
        httpx.Response(401, json={"message": f"rejected {API_KEY}"}),
    )
    client = _client(_settings(), transport)

    with pytest.raises(GatewayError) as caught:
        client.embed("текст", "doc")

    assert API_KEY not in str(caught.value)
    assert "авторизац" in str(caught.value)


def test_overlong_text_has_no_vector() -> None:
    transport = RecordingTransport(
        httpx.Response(400, json={"error": "number of tokens must be no more than 2048"}),
    )
    client = _client(_settings(), transport)

    with pytest.raises(GatewayError, match="предел токенов") as caught:
        client.embed("слишком длинный текст", "doc")

    assert "embedding" not in str(caught.value)


def test_provider_log_keeps_the_text_and_hides_the_key(caplog) -> None:
    caplog.set_level(logging.INFO, logger="yandex_gateway.client")
    transport = RecordingTransport(_embedding_response())
    client = _client(_settings(), transport)

    client.embed("текст документа", "doc")

    assert "текст документа" in caplog.text
    assert "<256 floats>" in caplog.text
    assert "0.1, 0.1" not in caplog.text
    assert API_KEY not in caplog.text


def test_auth_error_log_hides_the_key(caplog) -> None:
    caplog.set_level(logging.INFO, logger="yandex_gateway.client")
    transport = RecordingTransport(httpx.Response(401, json={"message": f"rejected {API_KEY}"}))
    client = _client(_settings(), transport)

    with pytest.raises(GatewayError):
        client.embed("текст", "doc")

    assert API_KEY not in caplog.text
    assert "***" in caplog.text


def test_dimension_mismatch_is_an_error() -> None:
    transport = RecordingTransport(_embedding_response(size=3))
    client = _client(_settings(), transport)

    with pytest.raises(GatewayError, match="размерност"):
        client.embed("текст", "doc")
