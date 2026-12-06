import json

import httpx
from fastapi.testclient import TestClient

from yandex_gateway.app import create_app
from yandex_gateway.config import Settings


def _settings() -> Settings:
    return Settings(
        folder_id="",
        api_key=None,
        iam_token=None,
        completion_model="yandexgpt",
        completion_version="latest",
        embedding_dim=None,
    )


def test_health_and_dimension_do_not_call_yandex() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500)

    app = create_app(_settings(), transport=httpx.MockTransport(handler))
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/v1/embedding-dimension").json() == {"dimension": 256}
    assert calls == []


def test_model_call_without_credentials_returns_error_without_secret() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500, text="secret-should-not-leak")

    app = create_app(_settings(), transport=httpx.MockTransport(handler))
    client = TestClient(app)

    embedding = client.post("/v1/embeddings", json={"text": "текст", "kind": "doc"})
    completion = client.post(
        "/v1/completions",
        json={"messages": [{"role": "user", "text": "вопрос"}]},
    )

    assert embedding.status_code == 400
    assert completion.status_code == 400
    assert "secret-should-not-leak" not in embedding.text
    assert "secret-should-not-leak" not in completion.text
    assert calls == []


def test_tool_completion_returns_text_and_hides_the_key() -> None:
    secret = "super-secret-key"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["completionOptions"]["stream"] is False
        assert body["tools"][0]["function"]["name"] == "end_dialog"
        assert secret not in request.headers.get("x-folder-id", "")
        return httpx.Response(
            200,
            json={
                "alternatives": [
                    {
                        "message": {"role": "assistant", "text": "ответ"},
                        "status": "ALTERNATIVE_STATUS_FINAL",
                    }
                ],
                "modelVersion": "gpt-1",
            },
        )

    settings = Settings(
        folder_id="b1gfolder",
        api_key=secret,
        iam_token=None,
        completion_model="yandexgpt",
        completion_version="latest",
        embedding_dim=None,
    )
    app = create_app(settings, transport=httpx.MockTransport(handler))
    client = TestClient(app)

    response = client.post(
        "/v1/tool-completions",
        json={
            "messages": [{"role": "user", "text": "вопрос"}],
            "tools": [
                {
                    "function": {
                        "name": "end_dialog",
                        "description": "Завершает диалог",
                        "parameters": {"type": "object", "properties": {}},
                    }
                }
            ],
            "temperature": 0,
            "max_tokens": 2000,
        },
    )

    assert response.status_code == 200
    assert response.json() == {"text": "ответ", "tool_calls": [], "model_version": "gpt-1"}
    assert secret not in response.text

    denied = client.post(
        "/v1/tool-completions",
        json={
            "messages": [{"role": "user", "text": "вопрос"}],
            "tools": [
                {"function": {"name": " ", "description": "", "parameters": {"type": "object"}}}
            ],
        },
    )
    failed = create_app(
        Settings(
            folder_id="b1gfolder",
            api_key=secret,
            iam_token=None,
            completion_model="yandexgpt",
            completion_version="latest",
            embedding_dim=None,
        ),
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(401, text=secret),
        ),
    )
    rejected = TestClient(failed).post(
        "/v1/tool-completions",
        json={
            "messages": [{"role": "user", "text": "вопрос"}],
            "tools": [
                {
                    "function": {
                        "name": "end_dialog",
                        "description": "Завершает диалог",
                        "parameters": {"type": "object", "properties": {}},
                    }
                }
            ],
        },
    )

    assert denied.status_code == 400
    assert secret not in denied.text
    assert rejected.status_code == 400
    assert secret not in rejected.text
    assert rejected.json()["detail"]
