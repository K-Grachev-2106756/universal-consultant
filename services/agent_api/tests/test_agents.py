from agent_api.errors import CollectionError
from agent_api.prompt import BUILTIN_IVR_PROMPT, BUILTIN_PROMPT
from agent_api.sql_tables import SqlCatalog
from agent_api.store import SettingsStore
from tests.test_collections import _service
from tests.test_run import _client


def test_agents_keep_separate_prompt_and_tools(tmp_path) -> None:
    client, gateway, _service_obj = _client(tmp_path)
    hotel = client.post("/agents", json={"name": " Отель "}).json()
    clinic = client.post("/agents", json={"name": "Клиника"}).json()
    hotel_headers = {"X-Agent-Id": hotel["id"]}

    saved = client.post("/agent/prompt", headers=hotel_headers, json={"prompt": " роль отеля "})
    added = client.post("/agent/tools", headers=hotel_headers, json={"kind": "end_dialog"})
    clinic_tools = client.get("/agent/tools", headers={"X-Agent-Id": clinic["id"]})
    clinic_prompt = client.get("/agent/prompt", headers={"X-Agent-Id": clinic["id"]})
    gateway.completion_text = "здравствуйте"
    run = client.post(
        "/agent/run",
        headers=hotel_headers,
        json={"messages": [{"role": "user", "text": "привет"}]},
    )

    assert hotel["name"] == "Отель"
    assert saved.status_code == 200
    assert saved.json()["prompt"] == "роль отеля"
    assert saved.json()["ivr"] == BUILTIN_IVR_PROMPT
    assert added.status_code == 200
    assert clinic_tools.json() == []
    assert clinic_prompt.json() == {
        "chat": BUILTIN_PROMPT,
        "ivr": BUILTIN_IVR_PROMPT,
        "prompt": BUILTIN_PROMPT,
    }
    assert run.status_code == 200
    call = gateway.tool_completions[0]
    assert call["messages"][0] == {"role": "system", "text": "роль отеля"}
    assert [tool["function"]["name"] for tool in call["tools"]] == ["end_dialog"]


def test_blank_and_duplicate_names_are_rejected(tmp_path) -> None:
    client, _gateway, _service_obj = _client(tmp_path)

    blank = client.post("/agents", json={"name": "  "})
    created = client.post("/agents", json={"name": "Отель"})
    duplicate = client.post("/agents", json={"name": "Отель"})
    missing = client.get("/agent/tools", headers={"X-Agent-Id": "missing"})

    assert blank.status_code == 400
    assert blank.json()["detail"] == "Укажите имя агента."
    assert created.status_code == 200
    assert duplicate.status_code == 400
    assert duplicate.json()["detail"] == "Агент с таким именем уже есть."
    assert missing.status_code == 400
    assert missing.json()["detail"] == "Агент не найден."
    assert client.get("/agents").json() == [created.json()]


def test_rename_agent_keeps_the_id(tmp_path) -> None:
    client, _gateway, _service_obj = _client(tmp_path)
    hotel = client.post("/agents", json={"name": "Отель"}).json()
    client.post("/agents", json={"name": "Клиника"})

    renamed = client.put(f"/agents/{hotel['id']}", json={"name": " Гостиница "})
    same = client.put(f"/agents/{hotel['id']}", json={"name": "Гостиница"})
    duplicate = client.put(f"/agents/{hotel['id']}", json={"name": "Клиника"})
    missing = client.put("/agents/missing", json={"name": "Другой"})
    blank = client.put(f"/agents/{hotel['id']}", json={"name": " "})

    assert renamed.status_code == 200
    assert renamed.json() == {"id": hotel["id"], "name": "Гостиница"}
    assert same.status_code == 200
    assert duplicate.status_code == 400
    assert duplicate.json()["detail"] == "Агент с таким именем уже есть."
    assert missing.status_code == 400
    assert missing.json()["detail"] == "Агент не найден."
    assert blank.status_code == 400
    assert blank.json()["detail"] == "Укажите имя агента."
    assert client.get("/agents").json()[0]["name"] == "Гостиница"


def test_delete_agent_keeps_the_other_and_the_collections(tmp_path) -> None:
    client, _gateway, service = _client(tmp_path)
    service.create("hotel")
    hotel = client.post("/agents", json={"name": "Отель"}).json()
    clinic = client.post("/agents", json={"name": "Клиника"}).json()
    headers = {"X-Agent-Id": clinic["id"]}
    client.post("/agent/tools", headers=headers, json={"kind": "end_dialog"})

    deleted = client.delete(f"/agents/{hotel['id']}")
    again = client.delete(f"/agents/{hotel['id']}")

    assert deleted.status_code == 200
    assert deleted.json() == {"status": "deleted"}
    assert [item["name"] for item in client.get("/agents").json()] == ["Клиника"]
    assert client.get("/agent/tools", headers=headers).json()[0]["kind"] == "end_dialog"
    assert [item.name for item in service.list_collections()] == ["hotel"]
    assert again.status_code == 400
    assert again.json()["detail"] == "Агент не найден."


def test_legacy_settings_become_one_agent(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        '{"rag_collection": "hotel", "collections": {}, "system_prompt": "роль", '
        '"tools": [{"id": "abc", "kind": "end_dialog", "collection": null}]}',
        encoding="utf-8",
    )
    store = SettingsStore(path)

    agents = store.list_agents()

    assert [agent.name for agent in agents] == ["Агент"]
    assert store.prompt(agents[0].id) == "роль"
    assert store.rag_of(agents[0].id) == "hotel"
    assert [(tool.id, tool.kind) for tool in store.list_tools(agents[0].id)] == [
        ("abc", "end_dialog")
    ]
    assert store.prompt() == BUILTIN_PROMPT
    assert store.rag_collection is None
    assert store.list_tools() == []
    again = SettingsStore(path).list_agents()
    assert again[0].id == agents[0].id


def test_deleting_a_collection_drops_it_from_each_agent(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")
    service.create("clinic")
    hotel = service.store.create_agent("Отель")
    clinic = service.store.create_agent("Клиника")
    service.add_tool("knowledge_search", "hotel", hotel.id)
    service.add_tool("end_dialog", agent_id=hotel.id)
    service.add_tool("knowledge_search", "hotel", clinic.id)
    service.select("hotel", hotel.id)

    service.delete("hotel")

    assert [(tool.kind, tool.collection) for tool in service.list_tools(hotel.id)] == [
        ("end_dialog", None)
    ]
    assert service.list_tools(clinic.id) == []
    assert service.selected(hotel.id) is None


def test_another_agent_can_query_the_same_table_until_it_is_deleted(tmp_path) -> None:
    client, _gateway, service = _client(tmp_path)
    service.create("hotel")
    hotel = client.post("/agents", json={"name": "Отель"}).json()
    clinic = client.post("/agents", json={"name": "Клиника"}).json()
    catalog = SqlCatalog(service.store)
    catalog.create("prices", [("rooms.csv", b"name,price\nquiet,10\n")], ",")
    catalog.save_column("prices", "rooms", "name", "TEXT", "название")
    catalog.save_column("prices", "rooms", "price", "INTEGER", "цена")
    body = {"kind": "text2sql", "sql_base": "prices", "table": "rooms"}

    for agent in (hotel, clinic):
        headers = {"X-Agent-Id": agent["id"]}
        assert (
            client.post("/agent/tools", headers=headers, json={"kind": "end_dialog"}).status_code
            == 200
        )
        assert (
            client.post("/agent/tools", headers=headers, json={"kind": "call_operator"}).status_code
            == 200
        )
        search = client.post(
            "/agent/tools",
            headers=headers,
            json={"kind": "knowledge_search", "collection": "hotel"},
        )
        added = client.post("/agent/tools", headers=headers, json=body)
        assert search.status_code == 200
        assert added.status_code == 200
        assert added.json()["sql_base"] == "prices"
        assert added.json()["table"] == "rooms"

    duplicate = client.post("/agent/tools", headers={"X-Agent-Id": hotel["id"]}, json=body)
    assert duplicate.status_code == 400
    try:
        catalog.delete_table("prices", "missing")
    except CollectionError as exc:
        assert "не найдена" in str(exc)
    else:
        raise AssertionError("неизвестная таблица удалилась")
    assert any(
        item["kind"] == "text2sql"
        for item in client.get("/agent/tools", headers={"X-Agent-Id": hotel["id"]}).json()
    )

    catalog.delete_table("prices", "rooms")

    for agent in (hotel, clinic):
        kinds = [
            item["kind"]
            for item in client.get("/agent/tools", headers={"X-Agent-Id": agent["id"]}).json()
        ]
        assert kinds == ["end_dialog", "call_operator", "knowledge_search"]
