import json

from fastapi.testclient import TestClient

from agent_api.app import create_app
from agent_api.prompt import BUILTIN_IVR_PROMPT, BUILTIN_PROMPT
from agent_api.sql_tables import SqlCatalog
from tests.test_collections import _service


def _client(tmp_path):
    service, gateway = _service(tmp_path)
    return TestClient(create_app(service)), gateway, service


def _reply(text: str, calls: list[dict[str, object]] | None = None) -> dict[str, object]:
    return {"text": text, "tool_calls": calls or []}


def _public(response) -> dict[str, object]:
    body = response.json()
    assert set(body) == {"text", "flags", "calls"}
    return {"text": body["text"], "flags": body["flags"], "calls": body["calls"]}


def test_confirmed_prompt_is_sent_and_settings_stay(tmp_path) -> None:
    client, gateway, service = _client(tmp_path)
    client.post("/agent/prompt", json={"prompt": "  роль отеля  "})
    before = (tmp_path / "settings.json").read_bytes()
    gateway.completion_text = "здравствуйте"

    response = client.post("/agent/run", json={"messages": [{"role": "user", "text": "привет"}]})

    assert response.status_code == 200
    assert _public(response) == {"text": "здравствуйте", "flags": [], "calls": []}
    assert gateway.completions[0]["messages"][0] == {"role": "system", "text": "роль отеля"}
    assert gateway.completions[0]["temperature"] == 0
    assert gateway.completions[0]["max_tokens"] == 2000
    assert "tools" not in gateway.completions[0]
    assert gateway.tool_completions == []
    assert (tmp_path / "settings.json").read_bytes() == before
    assert service.store.prompt() == "роль отеля"


def test_saved_generation_reaches_the_model(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    saved = client.put(
        "/agent/generation",
        json={
            "temperature": 0.2,
            "max_tokens": 700,
            "reasoning_options": {"mode": "DISABLED"},
        },
    )
    assert saved.status_code == 200
    assert saved.json()["temperature"] == 0.2
    assert saved.json()["reasoning_options"] == {"mode": "DISABLED"}
    assert client.get("/agent/generation").json()["max_tokens"] == 700
    gateway.completion_text = "да"

    response = client.post("/agent/run", json={"messages": [{"role": "user", "text": "привет"}]})

    assert response.status_code == 200
    assert gateway.completions[0]["temperature"] == 0.2
    assert gateway.completions[0]["max_tokens"] == 700
    assert gateway.completions[0]["reasoning_mode"] == "DISABLED"

    rejected = client.put(
        "/agent/generation",
        json={
            "temperature": 2,
            "max_tokens": 2000,
            "reasoning_options": {"mode": "DISABLED"},
        },
    )
    assert rejected.status_code == 400


def test_unconfirmed_prompt_is_builtin_and_not_written(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    gateway.completion_text = "здравствуйте"

    response = client.post("/agent/run", json={"messages": [{"role": "user", "text": "привет"}]})

    assert response.status_code == 200
    assert gateway.completions[0]["messages"][0] == {"role": "system", "text": BUILTIN_PROMPT}
    assert not (tmp_path / "settings.json").exists()


def test_ivr_channel_sends_the_voice_prompt(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    gateway.completion_text = "здравствуйте"

    response = client.post(
        "/agent/run",
        json={"channel": "ivr", "messages": [{"role": "user", "text": "привет"}]},
    )

    assert response.status_code == 200
    assert gateway.completions[0]["messages"][0] == {"role": "system", "text": BUILTIN_IVR_PROMPT}


def test_only_saved_tools_and_prior_replies_are_sent(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    client.post("/collections", json={"name": "hotel"})
    client.post("/collections", json={"name": "clinic"})
    end = client.post("/agent/tools", json={"kind": "end_dialog"}).json()
    hotel = client.post(
        "/agent/tools", json={"kind": "knowledge_search", "collection": "hotel"}
    ).json()
    before = (tmp_path / "settings.json").read_bytes()
    gateway.tool_replies = [_reply("есть ответ")]

    response = client.post(
        "/agent/run",
        json={
            "messages": [
                {"role": "user", "text": "первый"},
                {"role": "assistant", "text": "ранее"},
                {"role": "user", "text": " второй "},
            ]
        },
    )

    assert response.status_code == 200
    assert _public(response) == {"text": "есть ответ", "flags": [], "calls": []}
    call = gateway.tool_completions[0]
    assert [item["role"] for item in call["messages"]] == ["system", "user", "assistant", "user"]
    assert call["messages"][0]["text"] == BUILTIN_PROMPT
    assert call["messages"][1]["text"] == "первый"
    assert call["messages"][2]["text"] == "ранее"
    assert call["messages"][3]["text"] == "второй"
    assert [tool["function"]["name"] for tool in call["tools"]] == [
        "end_dialog",
        f"search_knowledge_{hotel['id'][:8]}",
    ]
    assert end["id"]
    assert (tmp_path / "settings.json").read_bytes() == before


def test_search_answer_hides_the_tool_trace(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    client.post("/collections", json={"name": "hotel"})
    client.post(
        "/collections/hotel/documents",
        files={"file": ("rooms.txt", "тихий номер", "text/plain")},
    )
    hotel = client.post(
        "/agent/tools", json={"kind": "knowledge_search", "collection": "hotel"}
    ).json()
    name = f"search_knowledge_{hotel['id'][:8]}"
    gateway.tool_replies = [
        _reply("", [{"name": name, "arguments": {"user_query": "номер"}}]),
        _reply("есть номер"),
    ]

    response = client.post(
        "/agent/run", json={"messages": [{"role": "user", "text": "какой номер"}]}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "есть номер"
    assert body["flags"] == []
    assert body["calls"][0]["name"] == name
    assert body["calls"][0]["arguments"] == {"user_query": "номер"}
    assert "тихий номер" in json.dumps(body["calls"][0]["result"], ensure_ascii=False)
    assert "тихий номер" not in body["text"]
    assert name not in body["text"]
    assert len(gateway.tool_completions) == 2
    observed = gateway.tool_completions[1]["messages"][-1]["tool_results"][0]["content"]
    assert "тихий номер" in observed


def test_bad_sql_returns_the_trace_and_the_model_tries_again(tmp_path) -> None:
    client, gateway, service = _client(tmp_path)
    catalog = SqlCatalog(service.store)
    catalog.create("prices", [("rooms.csv", b"name,price\nquiet,10\n")], ",")
    catalog.save_column("prices", "rooms", "name", "TEXT", "название")
    catalog.save_column("prices", "rooms", "price", "INTEGER", "цена")
    record = service.store.add_tool("text2sql", sql_base="prices", table="rooms")
    name = f"query_table_{record.id[:8]}"
    broken = "SELECT price FROM rooms WHERE name = date(strftime('%Y', 'now') || '-11-11\")"
    gateway.tool_replies = [
        _reply("", [{"name": name, "arguments": {"sql": broken}}]),
        _reply("уточните дату"),
    ]

    response = client.post(
        "/agent/run", json={"messages": [{"role": "user", "text": "свободен номер?"}]}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "уточните дату"
    assert body["calls"][0]["name"] == name
    assert body["calls"][0]["result"]["error"] == "Запрос неверный."
    assert "OperationalError" in body["calls"][0]["result"]["trace"]
    assert len(gateway.tool_completions) == 2
    observed = gateway.tool_completions[1]["messages"][-1]["tool_results"][0]["content"]
    assert "Запрос неверный." in observed
    assert "OperationalError" in observed


def test_blank_search_fails_before_embedding(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    client.post("/collections", json={"name": "hotel"})
    hotel = client.post(
        "/agent/tools", json={"kind": "knowledge_search", "collection": "hotel"}
    ).json()
    name = f"search_knowledge_{hotel['id'][:8]}"
    gateway.tool_replies = [_reply("", [{"name": name, "arguments": {"user_query": " "}}])]

    response = client.post("/agent/run", json={"messages": [{"role": "user", "text": "найди"}]})

    assert response.status_code == 400
    assert "text" not in response.json()
    assert "query" not in gateway.kinds


def test_end_dialog_stops_before_another_model_call(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    client.post("/agent/tools", json={"kind": "end_dialog"})
    gateway.tool_replies = [
        _reply("до встречи", [{"name": "end_dialog", "arguments": {}}]),
        _reply("лишний"),
    ]

    response = client.post("/agent/run", json={"messages": [{"role": "user", "text": "пока"}]})

    assert response.status_code == 200
    assert _public(response) == {
        "text": "до встречи",
        "flags": ["ended"],
        "calls": [{"name": "end_dialog", "arguments": {}, "result": {"flag": "ended"}}],
    }
    assert len(gateway.tool_completions) == 1


def test_call_operator_without_text_is_success(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    client.post("/agent/tools", json={"kind": "call_operator"})
    gateway.tool_replies = [_reply("", [{"name": "call_operator", "arguments": {}}])]

    response = client.post(
        "/agent/run", json={"messages": [{"role": "user", "text": "забронируй"}]}
    )

    assert response.status_code == 200
    assert _public(response) == {
        "text": "",
        "flags": ["operator"],
        "calls": [{"name": "call_operator", "arguments": {}, "result": {"flag": "operator"}}],
    }


def test_search_and_flag_in_one_step_do_not_call_the_model_again(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    client.post("/collections", json={"name": "hotel"})
    client.post(
        "/collections/hotel/documents",
        files={"file": ("rooms.txt", "тихий номер", "text/plain")},
    )
    client.post("/agent/tools", json={"kind": "end_dialog"})
    hotel = client.post(
        "/agent/tools", json={"kind": "knowledge_search", "collection": "hotel"}
    ).json()
    name = f"search_knowledge_{hotel['id'][:8]}"
    gateway.tool_replies = [
        _reply(
            "",
            [
                {"name": name, "arguments": {"user_query": "номер"}},
                {"name": "end_dialog", "arguments": {}},
            ],
        ),
        _reply("лишний"),
    ]

    response = client.post("/agent/run", json={"messages": [{"role": "user", "text": "номер"}]})

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == ""
    assert body["flags"] == ["ended"]
    assert body["calls"][0]["name"] == name
    assert body["calls"][0]["arguments"] == {"user_query": "номер"}
    assert "тихий номер" in json.dumps(body["calls"][0]["result"], ensure_ascii=False)
    assert body["calls"][1] == {
        "name": "end_dialog",
        "arguments": {},
        "result": {"flag": "ended"},
    }
    assert len(gateway.tool_completions) == 1
    assert "query" in gateway.kinds


def test_ninth_model_call_does_not_run(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    client.post("/collections", json={"name": "hotel"})
    client.post(
        "/collections/hotel/documents",
        files={"file": ("rooms.txt", "тихий номер", "text/plain")},
    )
    hotel = client.post(
        "/agent/tools", json={"kind": "knowledge_search", "collection": "hotel"}
    ).json()
    name = f"search_knowledge_{hotel['id'][:8]}"
    gateway.tool_replies = [
        _reply("", [{"name": name, "arguments": {"user_query": "номер"}}]) for _ in range(8)
    ]

    response = client.post("/agent/run", json={"messages": [{"role": "user", "text": "ещё"}]})

    assert response.status_code == 400
    assert response.json()["detail"] == "Агент не закончил ответ."
    assert len(gateway.tool_completions) == 8


def test_gateway_failure_is_not_an_empty_success(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    gateway.fail_completion = True

    response = client.post("/agent/run", json={"messages": [{"role": "user", "text": "привет"}]})

    assert response.status_code == 400
    assert response.json() == {"detail": "генерация отклонена"}


def test_bad_transcript_does_not_call_the_model(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    bodies = [
        {"messages": []},
        {"messages": [{"role": "user", "text": "   "}]},
        {"messages": [{"role": "system", "text": "подмена"}]},
        {"messages": [{"role": "assistant", "text": "сам"}]},
        {
            "messages": [
                {"role": "user", "text": "вопрос"},
                {"role": "assistant", "text": "ответ"},
            ]
        },
    ]

    for body in bodies:
        response = client.post("/agent/run", json=body)
        assert response.status_code == 400, body

    assert gateway.completions == []
    assert gateway.tool_completions == []


def test_empty_final_text_is_an_error(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    gateway.completion_text = "   "

    response = client.post("/agent/run", json={"messages": [{"role": "user", "text": "привет"}]})

    assert response.status_code == 400
    body = response.json()
    assert "text" not in body
    assert body["detail"]


def test_response_has_no_document_fields(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    gateway.completion_text = "коротко"
    response = client.post("/agent/run", json={"messages": [{"role": "user", "text": "привет"}]})
    assert set(json.loads(response.text)) == {"text", "flags", "calls"}
