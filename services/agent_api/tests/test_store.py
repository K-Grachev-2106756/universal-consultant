import pytest

from agent_api.errors import CollectionError, PromptError
from agent_api.prompt import BUILTIN_PROMPT
from agent_api.store import GenerationSettings, SettingsStore


def test_settings_survive_a_new_store(tmp_path) -> None:
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    store.set_rag("hotel")
    store.set_chunking("hotel", 400, 40)

    again = SettingsStore(path)

    assert again.rag_collection == "hotel"
    chunking = again.get_collection("hotel")
    assert chunking is not None
    assert chunking.max_tokens == 400
    assert chunking.overlap == 40
    assert not path.with_name(path.name + ".tmp").exists()


def test_old_settings_have_an_empty_tool_list(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text('{"rag_collection": "hotel", "collections": {}}', encoding="utf-8")

    store = SettingsStore(path)

    assert store.list_tools() == []
    assert store.rag_collection == "hotel"


def test_tools_survive_a_new_store(tmp_path) -> None:
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    end = store.add_tool("end_dialog")
    search = store.add_tool("knowledge_search", "hotel")

    again = SettingsStore(path)

    assert [(tool.id, tool.kind, tool.collection) for tool in again.list_tools()] == [
        (end.id, "end_dialog", None),
        (search.id, "knowledge_search", "hotel"),
    ]


def test_tool_kind_and_collection_are_unique(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    store.add_tool("call_operator")
    store.add_tool("knowledge_search", "hotel")
    store.add_tool("knowledge_search", "clinic")

    with pytest.raises(CollectionError, match="уже добавлен"):
        store.add_tool("call_operator")
    with pytest.raises(CollectionError, match="уже добавлен"):
        store.add_tool("knowledge_search", "hotel")
    with pytest.raises(CollectionError, match="Неизвестный"):
        store.add_tool("weather")

    assert [(tool.kind, tool.collection) for tool in store.list_tools()] == [
        ("call_operator", None),
        ("knowledge_search", "hotel"),
        ("knowledge_search", "clinic"),
    ]


def test_remove_tool_leaves_the_other(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    first = store.add_tool("end_dialog")
    second = store.add_tool("call_operator")

    store.remove_tool(first.id)

    assert [tool.id for tool in store.list_tools()] == [second.id]
    with pytest.raises(CollectionError, match="не найден"):
        store.remove_tool(first.id)
    assert [tool.id for tool in store.list_tools()] == [second.id]


def test_collection_description_is_saved(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        '{"rag_collection": "hotel", "collections": {"hotel": {"max_tokens": 512, "overlap": 64}}}',
        encoding="utf-8",
    )
    store = SettingsStore(path)
    record = store.get_collection("hotel")
    assert record is not None
    assert record.description == ""

    store.set_description("hotel", "  номера и цены ")
    again = SettingsStore(path)
    saved = again.get_collection("hotel")
    assert saved is not None
    assert saved.description == "номера и цены"
    assert saved.max_tokens == 512
    with pytest.raises(CollectionError, match="Опишите"):
        again.set_description("hotel", " ")
    kept = again.get_collection("hotel")
    assert kept is not None
    assert kept.description == "номера и цены"


def test_old_settings_keep_the_builtin_prompt(tmp_path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        '{"rag_collection": "hotel", "collections": {}, '
        '"tools": [{"id": "abc", "kind": "end_dialog", "collection": null}]}',
        encoding="utf-8",
    )
    before = path.read_text(encoding="utf-8")

    store = SettingsStore(path)

    assert store.prompt() == BUILTIN_PROMPT
    assert store.rag_collection == "hotel"
    assert [(tool.id, tool.kind) for tool in store.list_tools()] == [("abc", "end_dialog")]
    assert path.read_text(encoding="utf-8") == before
    assert "system_prompt" not in before


def test_generation_is_saved_per_agent(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")
    hotel = store.create_agent("Отель")
    clinic = store.create_agent("Клиника")

    saved = store.save_generation(
        GenerationSettings(
            temperature=0.4,
            max_tokens=700,
            reasoning_options={"mode": "ENABLED_HIDDEN"},
        ),
        hotel.id,
    )

    assert saved.temperature == 0.4
    assert saved.max_tokens == 700
    again = SettingsStore(tmp_path / "settings.json")
    assert again.generation_of(hotel.id).reasoning_options.mode == "ENABLED_HIDDEN"
    assert again.generation_of(clinic.id) == GenerationSettings()
    with pytest.raises(CollectionError, match="Температура"):
        store.save_generation(GenerationSettings(temperature=1.5), hotel.id)
    assert store.generation_of(hotel.id).temperature == 0.4


def test_confirmed_prompt_survives_a_new_store(tmp_path) -> None:
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    store.confirm_prompt("  роль консультанта  ")

    again = SettingsStore(path)

    assert again.prompt() == "роль консультанта"
    with pytest.raises(PromptError, match="пустой"):
        again.confirm_prompt("   ")
    assert again.prompt() == "роль консультанта"
    assert SettingsStore(path).prompt() == "роль консультанта"
