import sqlite3
from io import BytesIO
from pathlib import Path

import pytest
from openpyxl import Workbook

from agent_api.errors import CollectionError
from agent_api.sql_tables import MAX_UPLOAD_BYTES, SqlCatalog
from agent_api.store import SettingsStore


def _catalog(tmp_path: Path) -> SqlCatalog:
    return SqlCatalog(SettingsStore(tmp_path / "settings.json"))


def _rooms_csv() -> bytes:
    return b"name,price\nquiet,10\nloud,20\n"


def test_old_settings_keep_rag_and_have_no_sql_bases(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        '{"rag_collection":"hotel","collections":{"hotel":{"description":"номера"}}}',
        encoding="utf-8",
    )

    store = SettingsStore(path)

    assert store.list_sql_bases() == []
    assert store.rag_collection == "hotel"
    hotel = store.get_collection("hotel")
    assert hotel is not None
    assert hotel.description == "номера"
    assert "sql_bases" not in path.read_text(encoding="utf-8")


def test_duplicate_base_name_keeps_the_first(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    catalog.create("prices", [("rooms.csv", _rooms_csv())], ",")

    with pytest.raises(CollectionError, match="уже есть"):
        catalog.create("prices", [("rooms.csv", b"name\nother\n")], ",")

    assert catalog.read("prices", "rooms", "SELECT name FROM rooms")[0]["name"] == "quiet"


def test_rows_survive_a_new_store(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    SqlCatalog(SettingsStore(path)).create("prices", [("rooms.csv", _rooms_csv())], ",")

    again = SqlCatalog(SettingsStore(path))

    assert again.read("prices", "rooms", "SELECT name, price FROM rooms") == [
        {"name": "quiet", "price": 10},
        {"name": "loud", "price": 20},
    ]


def test_comma_csv_suggests_types_and_needs_a_separator(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    created = catalog.create("prices", [("rooms.csv", _rooms_csv())], ",")
    tables = created["tables"]
    assert isinstance(tables, list)
    columns = tables[0]["columns"]
    assert columns == [
        {"name": "name", "type": "TEXT", "description": ""},
        {"name": "price", "type": "INTEGER", "description": ""},
    ]

    with pytest.raises(CollectionError, match="разделитель"):
        catalog.create("other", [("rooms.csv", _rooms_csv())], None)
    assert catalog.store.sql_base("other") is None


def test_duplicate_table_name_writes_nothing(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)

    with pytest.raises(CollectionError, match="уже есть"):
        catalog.create(
            "prices",
            [("rooms.csv", _rooms_csv()), ("rooms.txt", b"name;price\nquiet;10\n")],
            ",",
        )

    assert catalog.store.list_sql_bases() == []
    assert not (tmp_path / "sql").exists()


def test_oversized_file_is_rejected(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)

    with pytest.raises(CollectionError, match="20"):
        catalog.create("prices", [("rooms.csv", b"x" * (MAX_UPLOAD_BYTES + 1))], ",")

    assert catalog.store.list_sql_bases() == []


def test_workbook_sheets_become_tables_and_an_empty_sheet_is_skipped(tmp_path: Path) -> None:
    book = Workbook()
    rooms = book.active
    assert rooms is not None
    rooms.title = "rooms"
    rooms.append(["name", "price"])
    rooms.append(["quiet", 10])
    book.create_sheet("empty")
    prices = book.create_sheet("prices")
    prices.append(["amount"])
    prices.append([5.5])
    payload = BytesIO()
    book.save(payload)
    catalog = _catalog(tmp_path)

    created = catalog.create("hotel", [("book.xlsx", payload.getvalue())], None)

    tables = created["tables"]
    assert isinstance(tables, list)
    assert [table["name"] for table in tables] == ["rooms", "prices"]
    assert tables[0]["columns"][1]["type"] == "INTEGER"
    assert tables[1]["columns"][0]["type"] == "REAL"
    assert catalog.read("hotel", "prices", "SELECT amount FROM prices") == [{"amount": 5.5}]


def test_json_shapes(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    catalog.create(
        "prices",
        [("rooms.json", b'[{"name":"quiet","price":10},{"name":"loud"}]')],
        None,
    )
    assert catalog.read("prices", "rooms", "SELECT name, price FROM rooms") == [
        {"name": "quiet", "price": 10},
        {"name": "loud", "price": None},
    ]

    catalog.create("notes", [("note.json", b'{"name":"quiet"}')], None)
    assert catalog.read("notes", "note", "SELECT name FROM note") == [{"name": "quiet"}]

    with pytest.raises(CollectionError, match="JSON"):
        catalog.create("wrapped", [("items.json", b'{"items":[{"name":"quiet"}]}')], None)
    with pytest.raises(CollectionError, match="JSON"):
        catalog.create("numbers", [("nums.json", b"[1, 2]")], None)
    assert catalog.store.sql_base("wrapped") is None
    assert catalog.store.sql_base("numbers") is None


def test_sqlite_file_copies_tables_without_foreign_keys(tmp_path: Path) -> None:
    source = tmp_path / "source.sqlite"
    connection = sqlite3.connect(source)
    connection.execute("CREATE TABLE rooms (name TEXT)")
    connection.execute("INSERT INTO rooms VALUES ('quiet')")
    connection.execute(
        "CREATE TABLE prices (amount INTEGER, room TEXT, FOREIGN KEY(room) REFERENCES rooms(name))"
    )
    connection.execute("INSERT INTO prices VALUES (10, 'quiet')")
    connection.commit()
    connection.close()
    catalog = _catalog(tmp_path)

    created = catalog.create("hotel", [("data.sqlite", source.read_bytes())], None)

    tables = created["tables"]
    assert isinstance(tables, list)
    assert {table["name"] for table in tables} == {"rooms", "prices"}
    imported = sqlite3.connect(tmp_path / "sql" / "hotel.sqlite")
    schema = imported.execute("SELECT sql FROM sqlite_master WHERE name = 'prices'").fetchone()[0]
    assert "FOREIGN" not in schema.upper()
    assert imported.execute("PRAGMA foreign_key_list(prices)").fetchall() == []
    imported.close()

    with pytest.raises(CollectionError, match="SQLite"):
        catalog.create("foreign", [("data.sqlite", b"not a database")], None)
    assert catalog.store.sql_base("foreign") is None


def test_saved_column_annotation_survives_a_new_store(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    catalog = SqlCatalog(SettingsStore(path))
    catalog.create("prices", [("rooms.csv", _rooms_csv())], ",")
    assert catalog.marked("prices", "rooms") is False

    catalog.save_column("prices", "rooms", "name", "TEXT", "название")
    assert catalog.marked("prices", "rooms") is False
    with pytest.raises(CollectionError, match="Опишите"):
        catalog.save_column("prices", "rooms", "price", "INTEGER", "  ")
    with pytest.raises(CollectionError, match="тип"):
        catalog.save_column("prices", "rooms", "price", "BLOB", "цена")

    catalog.save_column("prices", "rooms", "price", "REAL", "цена")
    again = SqlCatalog(SettingsStore(path))
    price = again.columns("prices", "rooms")[1]
    assert price.type == "REAL"
    assert price.description == "цена"
    assert again.marked("prices", "rooms") is True
    declared = sqlite3.connect(tmp_path / "sql" / "prices.sqlite")
    schema = declared.execute("SELECT sql FROM sqlite_master WHERE name = 'rooms'").fetchone()[0]
    assert "INTEGER" in schema
    assert declared.execute("SELECT price FROM rooms").fetchone()[0] == 10
    declared.close()


def test_delete_table_leaves_the_other_and_unknown_names_fail(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    catalog.create(
        "hotel",
        [("rooms.csv", b"name\nquiet\n"), ("prices.csv", b"amount\n10\n")],
        ",",
    )

    catalog.delete_table("hotel", "rooms")

    kept = catalog.store.sql_base("hotel")
    assert kept is not None
    assert [table.name for table in kept.tables] == ["prices"]
    with pytest.raises(CollectionError, match="не найдена"):
        catalog.read("hotel", "rooms", "SELECT name FROM rooms")
    assert catalog.read("hotel", "prices", "SELECT amount FROM prices") == [{"amount": 10}]

    catalog.delete_base("hotel")
    assert catalog.store.sql_base("hotel") is None
    assert not (tmp_path / "sql" / "hotel.sqlite").exists()
    with pytest.raises(CollectionError, match="не найдена"):
        catalog.delete_base("missing")
    with pytest.raises(CollectionError, match="не найдена"):
        catalog.delete_table("missing", "rooms")


def test_read_returns_at_most_fifty_rows_in_table_order(tmp_path: Path) -> None:
    body = "name\n" + "".join(f"n{index}\n" for index in range(60))
    catalog = _catalog(tmp_path)
    catalog.create("prices", [("rooms.csv", body.encode())], ",")

    rows = catalog.read("prices", "rooms", "SELECT name FROM rooms")

    assert len(rows) == 50
    assert rows[0] == {"name": "n0"}
    assert rows[49] == {"name": "n49"}
    assert catalog.read("prices", "rooms", "SELECT name FROM rooms WHERE name = 'нет'") == []
    assert catalog.read("prices", "rooms", "SELECT name FROM rooms;")[0] == {"name": "n0"}


def test_read_rejects_another_table_a_second_statement_and_writes(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    catalog.create(
        "hotel",
        [("rooms.csv", _rooms_csv()), ("prices.csv", b"amount\n10\n")],
        ",",
    )
    before = catalog.read("hotel", "rooms", "SELECT name, price FROM rooms")

    with pytest.raises(CollectionError, match="другую таблицу"):
        catalog.read("hotel", "rooms", "SELECT amount FROM prices")
    with pytest.raises(CollectionError, match="один оператор"):
        catalog.read("hotel", "rooms", "SELECT name FROM rooms; SELECT name FROM rooms")
    with pytest.raises(CollectionError, match="меняет"):
        catalog.read("hotel", "rooms", "DELETE FROM rooms")
    with pytest.raises(CollectionError, match="меняет"):
        catalog.read("hotel", "rooms", "UPDATE rooms SET name = 'x'")
    with_query = catalog.read(
        "hotel",
        "rooms",
        "WITH s AS (SELECT name FROM rooms) SELECT name FROM s",
    )

    assert catalog.read("hotel", "rooms", "SELECT name, price FROM rooms") == before
    assert with_query[0] == {"name": "quiet"}


def test_preview_shows_five_rows_and_query_names_one_table(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    body = "name\n" + "".join(f"n{index}\n" for index in range(8))
    catalog.create(
        "hotel",
        [("rooms.csv", body.encode()), ("prices.csv", b"amount\n10\n")],
        ",",
    )

    preview = catalog.preview("hotel")
    rooms = next(item for item in preview if item["name"] == "rooms")
    rows = rooms["rows"]
    assert isinstance(rows, list)
    assert len(rows) == 5
    assert rows[0] == {"name": "n0"}
    assert catalog.query("hotel", "SELECT amount FROM prices") == [{"amount": 10}]
    with pytest.raises(CollectionError, match="одну таблицу"):
        catalog.query("hotel", "SELECT name FROM rooms, prices")
    with pytest.raises(CollectionError, match="пуст"):
        catalog.query("hotel", "  ")


def test_hyphenated_table_name_is_rejected(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)

    with pytest.raises(CollectionError, match="Дефис нельзя"):
        catalog.create(
            "hotel",
            [("hotels-availability.csv", b"room,date\nquiet,2026-11-16\n")],
            ",",
        )

    assert catalog.store.list_sql_bases() == []
    assert not (tmp_path / "sql").exists()


def test_base_name_is_not_a_table(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    catalog.create("hotels-availability", [("availability.csv", b"room\nquiet\n")], ",")

    with pytest.raises(CollectionError, match="Таблицы: availability"):
        catalog.query("hotels-availability", "select * from hotels-availability limit 3")


def test_lower_folds_cyrillic_in_a_room_name(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    payload = "room,date,available\nНомер «ДЕЛЮКС»,2026-11-16,True\n".encode()
    catalog.create("hotel", [("availability.csv", payload)], ",")

    rows = catalog.read(
        "hotel",
        "availability",
        "SELECT available FROM availability "
        "WHERE lower(room) LIKE '%делюкс%' AND date = '2026-11-16'",
    )

    assert rows == [{"available": 1}]


def test_dates_and_booleans_are_suggested(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    payload = b"room,date,available\ndeluxe,2026-11-16,True\ndeluxe,2026-11-17,False\n"

    created = catalog.create("hotel", [("availability.csv", payload)], ",")

    tables = created["tables"]
    assert isinstance(tables, list)
    assert [column["type"] for column in tables[0]["columns"]] == ["TEXT", "DATE", "BOOLEAN"]
    assert catalog.read("hotel", "availability", "SELECT date, available FROM availability") == [
        {"date": "2026-11-16", "available": 1},
        {"date": "2026-11-17", "available": 0},
    ]
    catalog.save_column("hotel", "availability", "date", "DATE", "дата заезда")
    catalog.save_column("hotel", "availability", "available", "BOOLEAN", "номер свободен")


def test_blank_sql_does_not_open_the_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = _catalog(tmp_path)
    catalog.create("prices", [("rooms.csv", _rooms_csv())], ",")
    (tmp_path / "sql" / "prices.sqlite").unlink()

    def opened(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("файл открыт")

    monkeypatch.setattr(sqlite3, "connect", opened)

    with pytest.raises(CollectionError, match="пуст"):
        catalog.read("prices", "rooms", "   ")


def test_examples_are_saved_and_a_bad_query_is_not(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    catalog = SqlCatalog(SettingsStore(path))
    catalog.create("prices", [("rooms.csv", _rooms_csv())], ",")

    with pytest.raises(CollectionError, match="Напишите вопрос"):
        catalog.save_examples(
            "prices", "rooms", [{"question": "  ", "sql": "SELECT price FROM rooms"}]
        )
    with pytest.raises(CollectionError, match="меняет данные"):
        catalog.save_examples(
            "prices",
            "rooms",
            [{"question": "удали номер", "sql": "DELETE FROM rooms"}],
        )
    assert catalog.examples("prices", "rooms") == []

    view = catalog.save_examples(
        "prices",
        "rooms",
        [{"question": "  сколько стоит тихий  ", "sql": " SELECT price FROM rooms "}],
    )
    assert view["tables"][0]["examples"] == [
        {"question": "сколько стоит тихий", "sql": "SELECT price FROM rooms"}
    ]
    reloaded = SqlCatalog(SettingsStore(path))
    assert reloaded.examples("prices", "rooms")[0].question == "сколько стоит тихий"
    cleared = reloaded.save_examples("prices", "rooms", [])
    assert cleared["tables"][0]["examples"] == []


def test_table_without_examples_field_is_not_rewritten(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        '{"sql_bases":[{"name":"prices","tables":[{"name":"rooms","columns":'
        '[{"name":"price","type":"INTEGER","description":"цена"}]}]}]}',
        encoding="utf-8",
    )

    store = SettingsStore(path)

    assert store.sql_base("prices").tables[0].examples == []
    assert "examples" not in path.read_text(encoding="utf-8")


def test_generate_example_returns_one_readable_statement(tmp_path: Path) -> None:
    catalog = _catalog(tmp_path)
    catalog.create("prices", [("rooms.csv", _rooms_csv())], ",")

    class Gateway:
        def __init__(self) -> None:
            self.calls = 0

        def complete(
            self, messages: list[dict[str, str]], *, temperature: float, max_tokens: int
        ) -> str:
            self.calls += 1
            assert temperature == 0
            assert "сколько стоит тихий" in messages[1]["text"]
            return "```sql\nSELECT price FROM rooms WHERE name = 'quiet'\n```"

    gateway = Gateway()
    with pytest.raises(CollectionError, match="Напишите вопрос"):
        catalog.generate_example(gateway, "prices", "rooms", "  ")
    assert gateway.calls == 0

    sql = catalog.generate_example(gateway, "prices", "rooms", "сколько стоит тихий")
    assert sql == "SELECT price FROM rooms WHERE name = 'quiet'"
    assert catalog.read("prices", "rooms", sql) == [{"price": 10}]

    class DeleteGateway:
        def complete(
            self, messages: list[dict[str, str]], *, temperature: float, max_tokens: int
        ) -> str:
            return "DELETE FROM rooms"

    with pytest.raises(CollectionError, match="меняет данные"):
        catalog.generate_example(DeleteGateway(), "prices", "rooms", "удали")
