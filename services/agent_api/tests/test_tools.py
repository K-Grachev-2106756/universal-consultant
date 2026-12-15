import json
import re

import pytest

from agent_api.collections import DocumentHit
from agent_api.errors import CollectionError
from agent_api.sql_tables import SqlCatalog
from agent_api.store import SettingsStore, ToolExample, ToolRecord
from agent_api.tools import CALL_OPERATOR, END_DIALOG, build_tools, envelopes, make_knowledge_search


def test_parameterless_tools_return_flags() -> None:
    assert END_DIALOG.invoke({}) == {"flag": "ended"}
    assert CALL_OPERATOR.invoke({}) == {"flag": "operator"}


def test_search_reads_its_collection_and_skips_embed_on_a_blank_query() -> None:
    calls: list[tuple[str, str, str, int | None]] = []

    def search(collection: str, query: str, limit: int | None = None) -> list[DocumentHit]:
        if not query.strip():
            calls.append((collection, query, "no-embed", limit))
            raise CollectionError("Запрос пустой.")
        calls.append((collection, query, "embed", limit))
        return [DocumentHit(document_name="rooms.txt", text="полный текст")]

    tool = make_knowledge_search("hotel", search, "search_knowledge_abcd1234", top_k=3)

    assert tool.invoke({"user_query": "номер"}) == ["полный текст"]
    with pytest.raises(CollectionError, match="пуст"):
        tool.invoke({"user_query": " "})
    assert calls == [("hotel", "номер", "embed", 3), ("hotel", " ", "no-embed", 3)]


def test_saved_tools_become_both_envelopes_without_calling_search() -> None:
    calls: list[str] = []

    def search(collection: str, query: str, limit: int | None = None) -> list[DocumentHit]:
        calls.append(collection)
        return [DocumentHit(document_name="rooms.txt", text=query)]

    records = [
        ToolRecord(id="abcdef1234567890", kind="end_dialog"),
        ToolRecord(id="1234abcd" + "0" * 24, kind="knowledge_search", collection="hotel"),
    ]
    tools = build_tools(records, search, {"hotel": "номера, цены и правила проживания"})
    assert calls == []

    end_openai, end_yandex = envelopes(tools[0])
    search_openai, search_yandex = envelopes(tools[1])

    assert end_openai["type"] == "function"
    assert set(end_yandex) == {"function"}
    assert end_openai["function"] == end_yandex["function"]
    parameters = end_openai["function"]["parameters"]
    assert parameters["type"] == "object"
    assert parameters["properties"] == {}
    assert isinstance(parameters["properties"], dict)
    assert json.dumps(parameters["properties"]) == "{}"
    assert "output" not in end_openai["function"]
    assert end_openai["function"]["name"] == "end_dialog"

    function = search_openai["function"]
    assert function == search_yandex["function"]
    assert function["name"] == "search_knowledge_1234abcd"
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", function["name"])
    assert "hotel" in function["description"]
    assert "номера, цены и правила проживания" in function["description"]
    assert "обязательно ссылайся" in function["description"]
    assert set(function["parameters"]["properties"]) == {"user_query"}
    assert function["parameters"]["properties"]["user_query"]["type"] == "string"
    assert function["parameters"]["required"] == ["user_query"]
    assert "hotel" not in json.dumps(function["parameters"])
    assert "type" in search_openai
    assert "type" not in search_yandex


def test_text2sql_rejects_unmarked_unknown_and_rag_collections(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    store.set_description("hotel", "номера")
    with pytest.raises(CollectionError, match="не является таблицей"):
        store.add_tool("text2sql", collection="hotel")
    with pytest.raises(CollectionError, match="не найдена"):
        store.add_tool("text2sql", sql_base="missing", table="rooms")

    catalog = SqlCatalog(store)
    catalog.create("prices", [("rooms.csv", b"name,price\nquiet,10\n")], ",")
    with pytest.raises(CollectionError, match="не размечена"):
        store.add_tool("text2sql", sql_base="prices", table="rooms")
    catalog.save_column("prices", "rooms", "name", "TEXT", "название")
    catalog.save_column("prices", "rooms", "price", "INTEGER", "цена")

    saved = store.add_tool("text2sql", sql_base="prices", table="rooms")
    assert (saved.kind, saved.sql_base, saved.table, saved.collection) == (
        "text2sql",
        "prices",
        "rooms",
        None,
    )
    with pytest.raises(CollectionError, match="уже добавлен"):
        store.add_tool("text2sql", sql_base="prices", table="rooms")


def test_table_query_envelope_reads_rows_and_skips_a_blank_sql(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    catalog = SqlCatalog(store)
    catalog.create("prices", [("rooms.csv", b"name,price\nquiet,10\n")], ",")
    catalog.save_column("prices", "rooms", "name", "TEXT", "название")
    catalog.save_column("prices", "rooms", "price", "INTEGER", "цена")
    record = store.add_tool("text2sql", sql_base="prices", table="rooms")
    reads: list[str] = []

    class Reader:
        def columns(self, base: str, table: str):
            return catalog.columns(base, table)

        def read(self, base: str, table: str, sql: str) -> list[dict[str, object]]:
            reads.append(sql)
            return catalog.read(base, table, sql)

    calls: list[str] = []

    def search(collection: str, query: str, limit: int | None = None) -> list[DocumentHit]:
        calls.append(collection)
        return [DocumentHit(document_name="rooms.txt", text=query)]

    tool = build_tools([record], search, tables=Reader())[0]
    openai, yandex = envelopes(tool)
    function = openai["function"]

    assert function == yandex["function"]
    assert function["name"] == f"query_table_{record.id[:8]}"
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", function["name"])
    assert "rooms" in function["description"]
    assert "name" in function["description"]
    assert "TEXT" in function["description"]
    assert "название" in function["description"]
    assert "price" in function["description"]
    assert "INTEGER" in function["description"]
    assert "цена" in function["description"]
    assert "Примеры" not in function["description"]
    assert "связ" not in function["description"].lower()
    assert set(function["parameters"]["properties"]) == {"sql"}
    assert function["parameters"]["properties"]["sql"]["type"] == "string"
    assert function["parameters"]["required"] == ["sql"]
    assert "prices" not in json.dumps(function["parameters"])
    assert "type" in openai
    assert "type" not in yandex
    assert calls == []
    assert tool.invoke({"sql": "SELECT price FROM rooms"}) == [{"price": 10}]
    blank = tool.invoke({"sql": " "})
    assert blank["error"] == "Запрос неверный."
    assert "Запрос пустой." in blank["trace"]
    assert reads == ["SELECT price FROM rooms"]
    assert calls == []

    record.examples = [
        ToolExample(question="сколько стоит тихий", arguments={"sql": "SELECT price FROM rooms"})
    ]
    taught = build_tools([record], search, tables=Reader())[0]
    assert "Примеры:" in taught.description
    assert "Вопрос: сколько стоит тихий" in taught.description
    assert "Запрос: SELECT price FROM rooms" in taught.description
    assert "связ" not in taught.description.lower()


def test_saved_tool_examples_and_a_custom_description_reach_the_model(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    catalog = SqlCatalog(store)
    catalog.create("prices", [("rooms.csv", b"name,price\nquiet,10\n")], ",")
    catalog.save_column("prices", "rooms", "name", "TEXT", "название")
    catalog.save_column("prices", "rooms", "price", "INTEGER", "цена")
    record = store.add_tool(
        "text2sql",
        sql_base="prices",
        table="rooms",
        description="Отвечай только ценой.",
        examples=[ToolExample(question="сколько", arguments={"sql": "SELECT price FROM rooms"})],
    )

    class Reader:
        def columns(self, base: str, table: str):
            return catalog.columns(base, table)

        def read(self, base: str, table: str, sql: str) -> list[dict[str, object]]:
            return catalog.read(base, table, sql)

    tool = build_tools([record], lambda _collection, _query, _limit=None: [], tables=Reader())[0]

    assert tool.description.startswith("Отвечай только ценой.")
    assert "Вопрос: сколько" in tool.description
    assert "Запрос: SELECT price FROM rooms" in tool.description
    assert tool.invoke({"sql": "SELECT price FROM rooms"}) == [{"price": 10}]

    with pytest.raises(CollectionError, match="от 1 до 50"):
        store.add_tool("knowledge_search", "hotel", top_k=0)


def test_a_custom_name_is_the_function_the_model_calls(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    record = store.add_tool("end_dialog", function_name="finish_chat")
    tool = build_tools([record], lambda _collection, _query, _limit=None: [])[0]
    assert tool.name == "finish_chat"

    with pytest.raises(CollectionError, match="уже есть"):
        store.add_tool("call_operator", function_name="finish_chat")
    with pytest.raises(CollectionError, match="латиница"):
        store.add_tool("call_operator", function_name="закончить")

    plain = store.add_tool("call_operator")
    seen = build_tools([plain], lambda _collection, _query, _limit=None: [])[0]
    assert seen.name == "call_operator"


def test_a_parameterless_tool_can_carry_a_few_shot(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    record = store.add_tool(
        "end_dialog",
        examples=[ToolExample(question="спасибо, всё", arguments={})],
    )
    tool = build_tools([record], lambda _collection, _query, _limit=None: [])[0]
    assert "Примеры реплик, на которые нужно вызвать инструмент:" in tool.description
    assert "- спасибо, всё" in tool.description
    assert "Вызов:" not in tool.description

    record.description = tool.description.replace(
        "- спасибо, всё", "Вопрос: спасибо, всё\nВызов: "
    ).replace("Примеры реплик, на которые нужно вызвать инструмент:", "Примеры:")
    record.examples = [
        ToolExample(question="Верните деньги", arguments={}),
        ToolExample(question="Я вас всех засужу", arguments={}),
    ]
    refreshed = build_tools([record], lambda _collection, _query, _limit=None: [])[0]
    assert "Вызов:" not in refreshed.description
    assert refreshed.description.count("Примеры") == 1
    assert "- Верните деньги" in refreshed.description
    assert "- Я вас всех засужу" in refreshed.description
