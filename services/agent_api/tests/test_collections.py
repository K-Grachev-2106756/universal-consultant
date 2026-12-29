import json

import pytest
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

from agent_api.chunking import CharTokenCounter
from agent_api.collections import CollectionService
from agent_api.errors import CollectionError
from agent_api.store import SettingsStore
from tests.fakes import FakeGateway, OrderedQdrant


def _service(tmp_path, gateway: FakeGateway | None = None) -> tuple[CollectionService, FakeGateway]:
    gateway = gateway or FakeGateway()
    service = CollectionService(
        qdrant=QdrantClient(":memory:"),
        gateway=gateway,
        store=SettingsStore(tmp_path / "settings.json"),
        counter=CharTokenCounter(),
        max_upload_bytes=1024,
    )
    return service, gateway


def test_create_uses_defaults_and_gateway_dimension(tmp_path) -> None:
    service, gateway = _service(tmp_path)

    created = service.create("hotel")

    assert created.distance == "cosine"
    assert created.hnsw_m == 16
    assert created.hnsw_ef_construct == 100
    assert created.vector_size == gateway.dimension == 256
    assert created.max_tokens == 512
    assert created.overlap == 64
    assert created.points_count == 0


def test_create_stores_supplied_chunking_and_rejects_a_bad_pair(tmp_path) -> None:
    service, _gateway = _service(tmp_path)

    created = service.create("hotel", max_tokens=200, overlap=20)

    assert created.max_tokens == 200
    assert created.overlap == 20
    with pytest.raises(CollectionError, match="меньше"):
        service.create("clinic", max_tokens=10, overlap=10)
    assert [item.name for item in service.list_collections()] == ["hotel"]


def test_custom_hyperparameters_are_stored(tmp_path) -> None:
    service, _gateway = _service(tmp_path)

    created = service.create("clinic", distance="dot", hnsw_m=32, hnsw_ef_construct=200)

    assert created.distance == "dot"
    assert created.hnsw_m == 32
    assert created.hnsw_ef_construct == 200


def test_duplicate_and_invalid_names(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")

    with pytest.raises(CollectionError, match="уже есть"):
        service.create("hotel", distance="euclid", hnsw_m=8, hnsw_ef_construct=8)
    with pytest.raises(CollectionError, match="Имя"):
        service.create("bad name")
    with pytest.raises(CollectionError, match="m должен"):
        service.create("other", hnsw_m=1)

    again = service.list_collections()
    assert again[0].distance == "cosine"
    assert again[0].hnsw_m == 16


def test_delete_missing_collection(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.store.add_tool("end_dialog")

    with pytest.raises(CollectionError, match="не найдена"):
        service.delete("missing")
    assert [tool.kind for tool in service.store.list_tools()] == ["end_dialog"]


def test_delete_drops_search_tools_for_that_collection(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")
    service.create("clinic")
    service.add_tool("end_dialog")
    service.add_tool("call_operator")
    service.add_tool("knowledge_search", "hotel")
    service.add_tool("knowledge_search", "clinic")

    service.delete("hotel")

    assert [(tool.kind, tool.collection) for tool in service.list_tools()] == [
        ("end_dialog", None),
        ("call_operator", None),
        ("knowledge_search", "clinic"),
    ]


def test_catalog_json_indexes_fulltext_only(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")
    payload = json.dumps(
        [
            {
                "name": "Номер «ДЕЛЮКС»",
                "description": "НЕ-В-ИНДЕКСЕ",
                "fulltext": "вид на внутренний дворик",
            },
            {"name": "Контакты для связи", "fulltext": "Москва, Охотный ряд"},
        ],
        ensure_ascii=False,
    ).encode()

    outcome = service.upload("hotel", "rooms.json", payload, None)

    assert outcome.documents == ["Номер «ДЕЛЮКС»", "Контакты для связи"]
    texts = _texts(service, "hotel")
    assert texts == {"вид на внутренний дворик", "Москва, Охотный ряд"}
    assert all("НЕ-В-ИНДЕКСЕ" not in text for text in texts)


def test_plain_text_uses_the_file_name(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")

    service.upload("hotel", "rooms.txt", "тихий номер".encode(), None)

    points, _offset = service.qdrant.scroll("hotel", limit=10, with_payload=True)
    assert points[0].payload["document_name"] == "rooms.txt"
    assert points[0].payload["text"] == "тихий номер"


def test_unsupported_empty_and_oversized_files_add_nothing(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")

    with pytest.raises(CollectionError, match="txt"):
        service.upload("hotel", "scan.pdf", b"%PDF", None)
    with pytest.raises(CollectionError, match="пуст"):
        service.upload("hotel", "empty.txt", b"   ", None)
    with pytest.raises(CollectionError, match="fulltext"):
        service.upload("hotel", "bad.json", b'{"name": "A", "description": "x"}', None)
    with pytest.raises(CollectionError, match="больше"):
        service.upload("hotel", "big.txt", b"x" * 1025, "1025")

    assert service.list_collections()[0].points_count == 0


def test_failed_embedding_keeps_previous_points(tmp_path) -> None:
    service, gateway = _service(tmp_path)
    service.create("hotel")
    service.upload("hotel", "rooms.txt", "первая версия".encode(), None)
    gateway.fail = True

    with pytest.raises(CollectionError, match="эмбеддинг"):
        service.upload("hotel", "rooms.txt", "вторая версия".encode(), None)

    assert _texts(service, "hotel") == {"первая версия"}


def test_second_upload_replaces_the_document(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")
    service.upload("hotel", "rooms.txt", "первая версия".encode(), None)

    service.upload("hotel", "rooms.txt", "вторая версия".encode(), None)

    assert _texts(service, "hotel") == {"вторая версия"}
    assert service.list_collections()[0].points_count == 1


def test_chunking_change_does_not_reindex(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")
    service.upload("hotel", "rooms.txt", "текст".encode(), None)

    updated = service.update_chunking("hotel", 128, 16)

    assert updated.max_tokens == 128
    assert updated.points_count == 1


def test_overlap_is_rejected_when_it_does_not_fit(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")

    with pytest.raises(CollectionError, match="меньше"):
        service.update_chunking("hotel", 32, 32)

    assert service.list_collections()[0].overlap == 64


def test_parent_text_lives_on_the_first_chunk_and_is_replaced(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")
    service.update_chunking("hotel", 4, 0)
    service.upload("hotel", "rooms.txt", b"abcdefgh", None)

    first = _by_index(service, "hotel")
    assert first[0]["parent_text"] == "abcdefgh"
    assert "parent_text" not in first[1]

    service.upload("hotel", "rooms.txt", b"ZZZZZZZZ", None)

    replaced = _by_index(service, "hotel")
    assert replaced[0]["parent_text"] == "ZZZZZZZZ"
    assert "parent_text" not in replaced[1]


def test_search_returns_unique_documents(tmp_path) -> None:
    service, gateway = _service(tmp_path)
    service.create("hotel")

    assert service.search("hotel", "есть ли номер") == []
    with pytest.raises(CollectionError, match="не найдена"):
        service.search("missing", "вопрос")
    kinds_before_blank = list(gateway.kinds)
    with pytest.raises(CollectionError, match="пуст"):
        service.search("hotel", "  ")
    assert gateway.kinds == kinds_before_blank == ["query"]

    for index in range(6):
        service.upload("hotel", f"d{index}.txt", f"doc-{index}".encode(), None)
    hits = service.search("hotel", "номер")

    assert len(hits) == 5
    assert len({hit.document_name for hit in hits}) == 5
    assert "completion" not in gateway.kinds

    service.create("notes")
    service.update_chunking("notes", 1, 0)
    service.upload("notes", "long.txt", b"abcd", None)
    collapsed = service.search("notes", "номер", 1)
    assert [(hit.document_name, hit.text) for hit in collapsed] == [("long.txt", "abcd")]

    service.qdrant.upsert(
        "notes",
        points=[
            PointStruct(
                id="6c0b5a3e-1c3a-4f0a-9e2d-7b6a1d4c8e22",
                vector=[0.0] * 256,
                payload={"document_name": "orphan.txt", "chunk_index": 0, "text": "нет родителя"},
            )
        ],
    )
    without_parent = service.search("notes", "номер", 5)
    assert [hit.document_name for hit in without_parent] == ["long.txt"]


def test_search_keeps_qdrant_order_for_euclidean_scores(tmp_path) -> None:
    gateway = FakeGateway()
    service = CollectionService(
        qdrant=OrderedQdrant(),
        gateway=gateway,
        store=SettingsStore(tmp_path / "settings.json"),
        counter=CharTokenCounter(),
        max_upload_bytes=1024,
    )

    hits = service.search("hotel", "вопрос")

    assert [hit.text for hit in hits] == ["ближе-по-метрике", "дальше-по-метрике"]
    assert [hit.document_name for hit in hits] == ["near.txt", "far.txt"]


def test_deleting_selected_collection_clears_the_choice(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")
    service.select("hotel")

    service.delete("hotel")

    assert service.selected() is None
    assert service.list_collections() == []


def test_documents_are_listed_and_removed_one_by_one(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    service.create("hotel")

    assert service.list_documents("hotel") == []
    service.upload("hotel", "b.txt", "второй".encode(), None)
    service.upload("hotel", "a.txt", "первый".encode(), None)
    assert service.list_documents("hotel") == ["a.txt", "b.txt"]

    service.delete_document("hotel", "a.txt")

    assert service.list_documents("hotel") == ["b.txt"]
    assert [hit.document_name for hit in service.search("hotel", "текст")] == ["b.txt"]
    with pytest.raises(CollectionError, match="не найден"):
        service.delete_document("hotel", "a.txt")
    assert service.list_documents("hotel") == ["b.txt"]


def _texts(service: CollectionService, name: str) -> set[str]:
    points, _offset = service.qdrant.scroll(name, limit=20, with_payload=True)
    return {point.payload["text"] for point in points}


def _by_index(service: CollectionService, name: str) -> dict[int, dict]:
    points, _offset = service.qdrant.scroll(name, limit=20, with_payload=True)
    return {point.payload["chunk_index"]: point.payload for point in points}
