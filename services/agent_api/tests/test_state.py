import json

import pytest

from agent_api.errors import CollectionError
from agent_api.state import StateField, accept_request, request_parameters
from agent_api.store import SettingsStore
from agent_api.tools import build_tools, envelopes
from tests.test_run import _client


def _fields() -> list[StateField]:
    return [
        StateField(key="full_name", label="ФИО", type="string", required=True),
        StateField(
            key="phone", label="Телефон", type="phone", required=True, description="для связи"
        ),
        StateField(key="guests", label="Гости", type="integer", required=False),
        StateField(
            key="room",
            label="Номер",
            type="enum",
            required=False,
            options=["стандарт", "люкс"],
        ),
    ]


def test_old_settings_have_no_state(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text('{"rag_collection": "hotel", "collections": {}}', encoding="utf-8")
    before = path.read_text(encoding="utf-8")

    store = SettingsStore(path)

    assert store.list_state() == []
    assert store.list_requests() == []
    assert path.read_text(encoding="utf-8") == before


def test_state_survives_restart_and_rejects_a_bad_field(tmp_path) -> None:
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    saved = store.save_state(_fields())

    again = SettingsStore(path)
    assert [field.key for field in again.list_state()] == ["full_name", "phone", "guests", "room"]
    assert again.list_state()[1].required is True
    assert again.list_state()[2].required is False
    assert saved[3].options == ["стандарт", "люкс"]

    with pytest.raises(CollectionError, match="латинским"):
        store.save_state([StateField(key="ФИО", label="Имя", type="string")])
    with pytest.raises(CollectionError, match="уже есть"):
        store.save_state([*_fields(), StateField(key="full_name", label="Ещё", type="string")])
    with pytest.raises(CollectionError, match="варианты"):
        store.save_state([StateField(key="room", label="Номер", type="enum", options=[" "])])
    assert [field.key for field in store.list_state()] == ["full_name", "phone", "guests", "room"]


def test_request_tool_requires_only_marked_fields(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    fields = store.save_state(_fields())
    record = store.add_tool("create_request")
    saved: list[dict[str, str | int]] = []

    def save(values: dict[str, str | int]) -> str:
        saved.append(values)
        return "req1"

    tool = build_tools(
        [record],
        lambda _collection, _query, _limit=None: [],
        state_fields=fields,
        save_request=save,
    )[0]
    openai, yandex = envelopes(tool)
    function = openai["function"]

    assert function == yandex["function"]
    assert function["name"] == f"create_request_{record.id[:8]}"
    assert function["parameters"]["required"] == ["full_name", "phone"]
    assert set(function["parameters"]["properties"]) == {"full_name", "phone", "guests", "room"}
    assert function["parameters"]["properties"]["guests"]["type"] == "integer"
    assert function["parameters"]["properties"]["phone"]["type"] == "string"
    assert "для связи" in function["parameters"]["properties"]["phone"]["description"]
    assert function["parameters"]["properties"]["room"]["enum"] == ["стандарт", "люкс"]
    assert "type" in openai
    assert "type" not in yandex

    missing = tool.invoke({"full_name": "Анна"})
    assert missing["ok"] is False
    assert missing["missing"] == ["phone"]
    assert saved == []

    done = tool.invoke(
        {"full_name": " Анна ", "phone": "+7 (999) 000-00-00", "guests": "2", "room": "люкс"}
    )
    assert done == {
        "ok": True,
        "request_id": "req1",
        "values": {"full_name": "Анна", "phone": "+79990000000", "guests": 2, "room": "люкс"},
        "flag": "request",
    }
    assert saved == [done["values"]]

    invalid = tool.invoke({"full_name": "Анна", "phone": "123", "room": "эконом"})
    assert invalid["ok"] is False
    assert "phone" in invalid["invalid"]
    assert "room" in invalid["invalid"]
    assert len(saved) == 1

    with pytest.raises(CollectionError, match="уже добавлен"):
        store.add_tool("create_request")


def test_accept_request_reports_a_bad_date() -> None:
    fields = [StateField(key="day", label="Дата", type="date", required=True)]
    assert accept_request(fields, {"day": "2026-02-31"})["invalid"] == ["day"]
    assert accept_request(fields, {"day": "2026-12-02"})["values"] == {"day": "2026-12-02"}
    assert request_parameters([])["required"] == []


def test_run_keeps_a_partial_request_and_stores_a_complete_one(tmp_path) -> None:
    client, gateway, service = _client(tmp_path)
    client.put(
        "/agent/state",
        json={
            "fields": [
                {"key": "full_name", "label": "ФИО", "type": "string", "required": True},
                {"key": "phone", "label": "Телефон", "type": "phone", "required": True},
            ]
        },
    )
    added = client.post("/agent/tools", json={"kind": "create_request"}).json()
    name = f"create_request_{added['id'][:8]}"
    gateway.tool_replies = [
        {
            "text": "нужен телефон",
            "tool_calls": [{"name": name, "arguments": {"full_name": "Анна"}}],
        },
        {"text": "какой телефон?", "tool_calls": []},
    ]

    partial = client.post("/agent/run", json={"messages": [{"role": "user", "text": "Анна"}]})

    assert partial.status_code == 200
    assert partial.json()["text"] == "какой телефон?"
    assert partial.json()["flags"] == []
    assert partial.json()["calls"][0]["result"]["missing"] == ["phone"]
    assert service.store.list_requests() == []
    observed = gateway.tool_completions[1]["messages"][-1]["tool_results"][0]["content"]
    assert json.loads(observed)["missing"] == ["phone"]
    assert "<state>" in gateway.tool_completions[0]["messages"][0]["text"]
    assert "full_name" in gateway.tool_completions[0]["messages"][0]["text"]
    assert gateway.tool_completions[0]["tools"][0]["function"]["parameters"]["required"] == [
        "full_name",
        "phone",
    ]

    gateway.tool_replies = [
        {
            "text": "записала",
            "tool_calls": [
                {"name": name, "arguments": {"full_name": "Анна", "phone": "+79990000000"}}
            ],
        },
        {"text": "заявка готова", "tool_calls": []},
    ]
    done = client.post(
        "/agent/run",
        json={
            "messages": [
                {"role": "user", "text": "Анна"},
                {"role": "assistant", "text": "какой телефон?"},
                {"role": "user", "text": "+79990000000"},
            ]
        },
    )

    assert done.status_code == 200
    assert done.json()["text"] == "заявка готова"
    assert done.json()["flags"] == ["request"]
    assert done.json()["calls"][0]["result"]["ok"] is True
    assert done.json()["calls"][0]["result"]["flag"] == "request"
    stored = service.store.list_requests()
    assert stored[0].values == {"full_name": "Анна", "phone": "+79990000000"}
    assert client.get("/agent/requests").json()["requests"][0]["id"] == stored[0].id


def test_agents_keep_separate_state(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    hotel = client.post("/agents", json={"name": "Отель"}).json()
    clinic = client.post("/agents", json={"name": "Клиника"}).json()
    headers = {"X-Agent-Id": hotel["id"]}

    saved = client.put(
        "/agent/state",
        headers=headers,
        json={"fields": [{"key": "full_name", "label": "ФИО", "type": "string", "required": True}]},
    )
    clinic_state = client.get("/agent/state", headers={"X-Agent-Id": clinic["id"]})
    gateway.completion_text = "здравствуйте"
    run = client.post(
        "/agent/run",
        headers=headers,
        json={"messages": [{"role": "user", "text": "привет"}]},
    )

    assert saved.status_code == 200
    assert saved.json()["fields"][0]["required"] is True
    assert clinic_state.json() == {"fields": []}
    assert run.status_code == 200
    assert "<state>" not in gateway.completions[0]["messages"][0]["text"]
