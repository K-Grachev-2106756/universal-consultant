import logging

from fastapi.testclient import TestClient

from agent_api.app import create_app
from agent_api.prompt import BUILTIN_IVR_PROMPT, BUILTIN_PROMPT
from tests.test_collections import _service


def test_request_body_is_logged_and_health_is_not(tmp_path, caplog) -> None:
    caplog.set_level(logging.INFO, logger="agent_api.access_log")
    service, _gateway = _service(tmp_path)
    client = TestClient(create_app(service))

    assert client.get("/health").status_code == 200
    created = client.post("/collections", json={"name": "hotel"})

    assert created.status_code == 200
    assert "/health" not in caplog.text
    assert "POST /collections status=200" in caplog.text
    assert "hotel" in caplog.text


def test_http_collection_flow(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    client = TestClient(create_app(service))

    created = client.post("/collections", json={"name": "hotel"})
    assert created.status_code == 200
    body = created.json()
    assert body["vector_size"] == 256
    assert body["max_tokens"] == 512
    assert body["overlap"] == 64

    listed = client.get("/collections")
    assert listed.json()[0]["name"] == "hotel"
    assert listed.json()[0]["points_count"] == 0

    uploaded = client.post(
        "/collections/hotel/documents",
        files={"file": ("rooms.txt", "тихий номер", "text/plain")},
    )
    assert uploaded.status_code == 200
    assert client.get("/collections").json()[0]["points_count"] == 1

    chunking = client.put(
        "/collections/hotel/chunking",
        json={"max_tokens": 200, "overlap": 20},
    )
    assert chunking.status_code == 200
    assert chunking.json()["points_count"] == 1
    assert chunking.json()["max_tokens"] == 200

    selected = client.put("/agent/rag-collection", json={"name": "hotel"})
    assert selected.json() == {"name": "hotel"}
    assert client.get("/agent/rag-collection").json() == {"name": "hotel"}

    found = client.post("/collections/hotel/search", json={"query": "номер"})
    assert found.status_code == 200
    assert found.json()[0]["document_name"] == "rooms.txt"
    assert found.json()[0]["text"] == "тихий номер"

    deleted = client.delete("/collections/hotel")
    assert deleted.status_code == 200
    assert client.get("/collections").json() == []
    assert client.get("/agent/rag-collection").json() == {"name": None}


def test_tool_routes(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    client = TestClient(create_app(service))
    client.post("/collections", json={"name": "hotel"})
    client.post("/collections", json={"name": "clinic"})
    client.put("/agent/rag-collection", json={"name": "hotel"})

    missing = client.post(
        "/agent/tools",
        json={"kind": "knowledge_search", "collection": "missing"},
    )
    assert missing.status_code == 400
    omitted = client.post("/agent/tools", json={"kind": "knowledge_search"})
    assert omitted.status_code == 400
    assert client.get("/agent/tools").json() == []

    end = client.post("/agent/tools", json={"kind": "end_dialog", "collection": "hotel"})
    assert end.status_code == 200
    assert end.json()["kind"] == "end_dialog"
    assert end.json()["collection"] is None
    duplicate = client.post("/agent/tools", json={"kind": "end_dialog"})
    assert duplicate.status_code == 400

    unknown = client.post("/agent/tools", json={"kind": "weather"})
    assert unknown.status_code == 400

    hotel = client.post("/agent/tools", json={"kind": "knowledge_search", "collection": "hotel"})
    clinic = client.post("/agent/tools", json={"kind": "knowledge_search", "collection": "clinic"})
    assert hotel.status_code == 200
    assert clinic.status_code == 200
    again = client.post("/agent/tools", json={"kind": "knowledge_search", "collection": "hotel"})
    assert again.status_code == 400

    listed = client.get("/agent/tools").json()
    assert [(item["kind"], item["collection"]) for item in listed] == [
        ("end_dialog", None),
        ("knowledge_search", "hotel"),
        ("knowledge_search", "clinic"),
    ]
    removed = client.delete(f"/agent/tools/{listed[0]['id']}")
    assert removed.status_code == 200
    assert [item["collection"] for item in client.get("/agent/tools").json()] == ["hotel", "clinic"]
    missing_tool = client.delete("/agent/tools/missing")
    assert missing_tool.status_code == 400


def test_tool_preview_update_and_improve(tmp_path) -> None:
    service, gateway = _service(tmp_path)
    client = TestClient(create_app(service))
    client.post("/collections", json={"name": "hotel"})
    client.put("/collections/hotel/description", json={"description": "номера"})
    added = client.post(
        "/agent/tools", json={"kind": "knowledge_search", "collection": "hotel", "top_k": 4}
    )
    assert added.status_code == 200
    assert added.json()["top_k"] == 4

    preview = client.post(
        "/agent/tools/preview",
        json={
            "kind": "knowledge_search",
            "collection": "hotel",
            "top_k": 4,
            "examples": [{"question": "тихий номер", "arguments": {"user_query": "тихий"}}],
        },
    )
    assert preview.status_code == 200
    assert "номера" in preview.json()["description"]
    assert "Верни не больше 4" in preview.json()["description"]
    assert "Вопрос: тихий номер" in preview.json()["description"]
    assert "Вызов: user_query=тихий" in preview.json()["description"]

    gateway.completion_text = "ищи короче"
    improved = client.post(
        "/agent/tools/improve",
        json={"description": preview.json()["description"], "conditions": "короче"},
    )
    assert improved.status_code == 200
    assert improved.json()["description"] == "ищи короче"
    assert "описание инструмента" in gateway.completions[-1]["messages"][1]["text"]

    saved = client.put(
        f"/agent/tools/{added.json()['id']}",
        json={
            "description": "ищи короче",
            "top_k": 4,
            "examples": [{"question": "тихий номер", "arguments": {"user_query": "тихий"}}],
            "collection": "hotel",
        },
    )
    assert saved.status_code == 200
    assert saved.json()["description"] == "ищи короче"
    assert saved.json()["examples"] == [
        {"question": "тихий номер", "arguments": {"user_query": "тихий"}}
    ]


def test_collection_description_route(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    client = TestClient(create_app(service))
    client.post("/collections", json={"name": "hotel"})

    blank = client.put("/collections/hotel/description", json={"description": "  "})
    assert blank.status_code == 400
    assert client.get("/collections").json()[0]["description"] == ""

    saved = client.put(
        "/collections/hotel/description",
        json={"description": " номера, цены и правила "},
    )
    assert saved.status_code == 200
    assert saved.json()["description"] == "номера, цены и правила"
    missing = client.put("/collections/missing/description", json={"description": "нет"})
    assert missing.status_code == 400


def test_prompt_routes(tmp_path) -> None:
    service, gateway = _service(tmp_path)
    client = TestClient(create_app(service))

    first = client.get("/agent/prompt")
    assert first.status_code == 200
    assert first.json() == {
        "chat": BUILTIN_PROMPT,
        "ivr": BUILTIN_IVR_PROMPT,
        "prompt": BUILTIN_PROMPT,
    }
    assert not (tmp_path / "settings.json").exists()

    blank = client.post("/agent/prompt", json={"prompt": "  "})
    assert blank.status_code == 400
    assert gateway.completions == []
    assert client.get("/agent/prompt").json()["prompt"] == BUILTIN_PROMPT

    saved = client.post("/agent/prompt", json={"prompt": "  роль  ", "conditions": "отель"})
    assert saved.status_code == 200
    assert saved.json()["chat"] == "роль"
    assert saved.json()["prompt"] == "роль"
    assert saved.json()["ivr"] == BUILTIN_IVR_PROMPT
    assert gateway.completions == []
    assert client.get("/agent/prompt").json()["prompt"] == "роль"

    gateway.completion_text = "  новая роль  "
    revised = client.post(
        "/agent/prompt/improve",
        json={"prompt": "роль {скобки}", "conditions": " отель "},
    )
    assert revised.status_code == 200
    assert revised.json() == {
        "chat": "новая роль",
        "ivr": "новая роль",
        "prompt": "новая роль",
    }
    assert len(gateway.completions) == 2
    assert client.get("/agent/prompt").json()["prompt"] == "роль"
    call = gateway.completions[0]
    assert call["temperature"] == 0
    assert call["max_tokens"] == 4000
    messages = call["messages"]
    assert messages[0] == {
        "role": "system",
        "text": (
            "Верни только исправленный системный промпт, без пояснений и без кавычек вокруг него."
        ),
    }
    assert "роль {скобки}" in messages[1]["text"]
    assert "отель" in messages[1]["text"]
    assert (
        "минимально откорректируй его таким образом, чтобы он удовлетворял условиям"
        in (messages[1]["text"])
    )
    assert "tools" not in call

    gateway.fail_completion = True
    failed = client.post("/agent/prompt/improve", json={"prompt": "роль", "conditions": "клиника"})
    assert failed.status_code == 400
    assert failed.json()["detail"] == "генерация отклонена"
    assert client.get("/agent/prompt").json()["prompt"] == "роль"

    gateway.fail_completion = False
    gateway.completion_text = "   "
    empty = client.post("/agent/prompt/improve", json={"prompt": "роль", "conditions": "ещё"})
    assert empty.status_code == 400
    assert client.get("/agent/prompt").json()["prompt"] == "роль"
