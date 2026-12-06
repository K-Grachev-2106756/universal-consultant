"""Независимые таблицы SQLite: загрузка файлов и чтение одного оператора."""

import csv
import json
import re
import sqlite3
import tempfile
from datetime import date, datetime
from io import BytesIO, StringIO
from pathlib import Path

from openpyxl import load_workbook

from agent_api.errors import CollectionError
from agent_api.sql_examples import Completer, suggest_sql
from agent_api.store import SettingsStore, SqlBase, SqlColumn, SqlExample, SqlTable

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,255}$")
TABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,254}$")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_ROWS = 50
PREVIEW_ROWS = 5
MAX_EXAMPLES = 20
MAX_QUESTION_LENGTH = 500
MAX_EXAMPLE_SQL_LENGTH = 2000
_WRITE = re.compile(
    r"\b(delete|update|insert|drop|attach|alter|pragma|create|replace|reindex|vacuum)\b",
    re.IGNORECASE,
)
_START = re.compile(r"(?is)(select|with)\b")


class SqlCatalog:
    def __init__(self, store: SettingsStore) -> None:
        self.store = store

    def file_of(self, name: str) -> Path:
        return self.store.path.parent / "sql" / f"{name}.sqlite"

    def create(
        self,
        name: str,
        files: list[tuple[str, bytes]],
        separator: str | None = None,
    ) -> dict[str, object]:
        base_name = name.strip()
        if not NAME_RE.fullmatch(base_name):
            raise CollectionError("Имя базы недопустимо.")
        if self.store.sql_base(base_name) is not None:
            raise CollectionError("База с таким именем уже есть.")
        if not files:
            raise CollectionError("Нужен файл.")
        for _filename, data in files:
            if len(data) > MAX_UPLOAD_BYTES:
                raise CollectionError("Файл больше 20 МиБ.")
        kinds = [_kind(filename) for filename, _data in files]
        if "sqlite" in kinds and len(files) != 1:
            raise CollectionError("Файл базы загружается отдельно.")
        if any(kind in {"csv", "txt"} for kind in kinds):
            if not separator:
                raise CollectionError("Укажите разделитель.")
            if len(separator) != 1:
                raise CollectionError("Разделитель должен быть одним символом.")
        tables = []
        for (filename, data), kind in zip(files, kinds, strict=True):
            tables.extend(_parse(filename, data, kind, separator))
        names = [table.name for table in tables]
        if len(names) != len(set(names)):
            raise CollectionError("Таблица с таким именем уже есть.")
        path = self.file_of(base_name)
        _write_database(path, tables)
        try:
            self.store.add_sql_base(
                SqlBase(
                    name=base_name,
                    tables=[
                        SqlTable(
                            name=table.name,
                            columns=[
                                SqlColumn(name=column, type=type_name, description="")
                                for column, type_name in table.columns
                            ],
                        )
                        for table in tables
                    ],
                )
            )
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return self.view(base_name)

    def view(self, name: str) -> dict[str, object]:
        base = self._require_base(name)
        return {
            "name": base.name,
            "tables": [_view_table(table) for table in base.tables],
        }

    def list_views(self) -> list[dict[str, object]]:
        return [self.view(base.name) for base in self.store.list_sql_bases()]

    def save_column(
        self,
        base_name: str,
        table_name: str,
        column_name: str,
        type_name: str,
        description: str,
    ) -> dict[str, object]:
        self.store.update_sql_column(base_name, table_name, column_name, type_name, description)
        return self.view(base_name)

    def save_examples(
        self,
        base_name: str,
        table_name: str,
        raw: list[dict[str, object]],
    ) -> dict[str, object]:
        if len(raw) > MAX_EXAMPLES:
            raise CollectionError("Слишком много примеров.")
        self._require_table(self._require_base(base_name), table_name)
        cleaned: list[SqlExample] = []
        for item in raw:
            question = str(item.get("question", "")).strip()
            sql = str(item.get("sql", "")).strip()
            if not question:
                raise CollectionError("Напишите вопрос.")
            if len(question) > MAX_QUESTION_LENGTH:
                raise CollectionError("Вопрос слишком длинный.")
            if len(sql) > MAX_EXAMPLE_SQL_LENGTH:
                raise CollectionError("Запрос слишком длинный.")
            self._accept_sql(base_name, table_name, sql)
            cleaned.append(SqlExample(question=question, sql=sql))
        self.store.replace_sql_examples(base_name, table_name, cleaned)
        return self.view(base_name)

    def generate_example(
        self,
        gateway: Completer,
        base_name: str,
        table_name: str,
        question: str,
        examples: list[SqlExample] | None = None,
    ) -> str:
        table = self._require_table(self._require_base(base_name), table_name)
        if examples is not None:
            table = table.model_copy(update={"examples": list(examples)})
        sql = suggest_sql(gateway, table, question)
        self._accept_sql(base_name, table_name, sql)
        return sql

    def check_sql(self, base_name: str, table_name: str, sql: str) -> None:
        self._accept_sql(base_name, table_name, sql)

    def examples(self, base_name: str, table_name: str) -> list[SqlExample]:
        table = self._require_table(self._require_base(base_name), table_name)
        return list(table.examples)

    def marked(self, base_name: str, table_name: str) -> bool:
        table = self._require_table(self._require_base(base_name), table_name)
        return _marked(table)

    def columns(self, base_name: str, table_name: str) -> list[SqlColumn]:
        table = self._require_table(self._require_base(base_name), table_name)
        return list(table.columns)

    def delete_table(self, base_name: str, table_name: str) -> None:
        base = self._require_base(base_name)
        self._require_table(base, table_name)
        path = self.file_of(base_name)
        if path.exists():
            connection = sqlite3.connect(path)
            try:
                connection.execute(f"DROP TABLE {_quote(table_name)}")
                connection.commit()
            finally:
                connection.close()
        self.store.remove_sql_table(base_name, table_name)

    def delete_base(self, base_name: str) -> None:
        self._require_base(base_name)
        self.file_of(base_name).unlink(missing_ok=True)
        self.store.remove_sql_base(base_name)

    def preview(self, base_name: str) -> list[dict[str, object]]:
        base = self._require_base(base_name)
        tables: list[dict[str, object]] = []
        for table in base.tables:
            if table.columns:
                fields = ", ".join(_quote(column.name) for column in table.columns)
                rows = self.read(
                    base_name,
                    table.name,
                    f"SELECT {fields} FROM {_quote(table.name)} LIMIT {PREVIEW_ROWS}",
                )
            else:
                rows = []
            tables.append({"name": table.name, "rows": rows})
        return tables

    def query(self, base_name: str, sql: str) -> list[dict[str, object]]:
        if not str(sql).strip():
            raise CollectionError("Запрос пустой.")
        base = self._require_base(base_name)
        statement = _statement(sql)
        mentioned = [table.name for table in base.tables if _mentions(statement, table.name)]
        if len(mentioned) != 1:
            names = ", ".join(table.name for table in base.tables)
            if _mentions(statement, base.name) and base.name not in mentioned:
                raise CollectionError(f"«{base.name}» — имя базы. Таблицы: {names}.")
            raise CollectionError(f"Укажите одну таблицу этой базы: {names}.")
        return self.read(base_name, mentioned[0], sql)

    def _accept_sql(self, base_name: str, table_name: str, sql: str) -> None:
        base = self._require_base(base_name)
        statement = _statement(sql)
        mentioned = [table.name for table in base.tables if _mentions(statement, table.name)]
        if mentioned != [table_name]:
            raise CollectionError(f"Укажите одну таблицу этой базы: {table_name}.")
        self.read(base_name, table_name, sql)

    def read(self, base_name: str, table_name: str, sql: str) -> list[dict[str, object]]:
        if not str(sql).strip():
            raise CollectionError("Запрос пустой.")
        base = self._require_base(base_name)
        self._require_table(base, table_name)
        statement = _statement(sql)
        _reject_other_tables(statement, base, table_name)
        known = [table.name for table in base.tables]
        known.extend(column.name for table in base.tables for column in table.columns)
        statement = _quote_known(statement, known)
        uri = self.file_of(base_name).as_uri() + "?mode=ro"
        try:
            connection = sqlite3.connect(uri, uri=True)
        except sqlite3.Error as exc:
            raise CollectionError("База не найдена.") from exc
        try:
            connection.row_factory = sqlite3.Row
            connection.create_function("lower", 1, _lower, deterministic=True)
            try:
                cursor = connection.execute(statement)
            except sqlite3.Error as exc:
                raise CollectionError("Запрос не выполнен.") from exc
            return [{key: row[key] for key in row} for row in cursor.fetchmany(MAX_ROWS)]
        finally:
            connection.close()

    def _require_base(self, name: str) -> SqlBase:
        base = self.store.sql_base(name)
        if base is None:
            raise CollectionError("База не найдена.")
        return base

    def _require_table(self, base: SqlBase, name: str) -> SqlTable:
        table = next((item for item in base.tables if item.name == name), None)
        if table is None:
            raise CollectionError("Таблица не найдена.")
        return table


class _Draft:
    def __init__(
        self, name: str, columns: list[tuple[str, str]], rows: list[tuple[object, ...]]
    ) -> None:
        self.name = name
        self.columns = columns
        self.rows = rows


def _kind(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    kinds = {
        ".csv": "csv",
        ".txt": "txt",
        ".xlsx": "xlsx",
        ".json": "json",
        ".sqlite": "sqlite",
        ".sqlite3": "sqlite",
        ".db": "sqlite",
    }
    kind = kinds.get(suffix)
    if kind is None:
        raise CollectionError("Неизвестный формат файла.")
    return kind


def _parse(filename: str, data: bytes, kind: str, separator: str | None) -> list[_Draft]:
    if kind in {"csv", "txt"}:
        return [_delimited(filename, data, separator or ",")]
    if kind == "xlsx":
        return _workbook(data)
    if kind == "json":
        return [_json_table(filename, data)]
    return _sqlite_tables(data)


def _table_name(filename: str) -> str:
    return _require_table_name(Path(filename).stem)


def _require_table_name(name: str) -> str:
    if not TABLE_NAME_RE.fullmatch(name):
        raise CollectionError("Имя таблицы может содержать только буквы, цифры и _. Дефис нельзя.")
    return name


def _delimited(filename: str, data: bytes, separator: str) -> _Draft:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CollectionError("Файл не читается как текст.") from exc
    rows = list(csv.reader(StringIO(text), delimiter=separator))
    if not rows:
        raise CollectionError("Файл не содержит заголовка.")
    return _from_rows(_table_name(filename), rows[0], rows[1:])


def _workbook(data: bytes) -> list[_Draft]:
    try:
        book = load_workbook(BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise CollectionError("Файл не является книгой Excel.") from exc
    tables: list[_Draft] = []
    try:
        for sheet in book.worksheets:
            rows = [list(row) for row in sheet.iter_rows(values_only=True)]
            if not rows or all(_blank(row) for row in rows):
                continue
            _require_table_name(sheet.title)
            tables.append(_from_rows(sheet.title, list(rows[0]), rows[1:]))
    finally:
        book.close()
    if not tables:
        raise CollectionError("В книге нет таблиц.")
    return tables


def _json_table(filename: str, data: bytes) -> _Draft:
    try:
        loaded = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CollectionError("JSON не является таблицей.") from exc
    if isinstance(loaded, list):
        if not loaded or any(not isinstance(item, dict) for item in loaded):
            raise CollectionError("JSON не является таблицей.")
        records = loaded
    elif isinstance(loaded, dict):
        records = [loaded]
    else:
        raise CollectionError("JSON не является таблицей.")
    if any(isinstance(value, (list, dict)) for record in records for value in record.values()):
        raise CollectionError("JSON не является таблицей.")
    keys: list[str] = []
    for record in records:
        for key in record:
            if key not in keys:
                keys.append(str(key))
    body = [[record.get(key) for key in keys] for record in records]
    return _from_rows(_table_name(filename), keys, body)


def _sqlite_tables(data: bytes) -> list[_Draft]:
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "source.sqlite"
        source.write_bytes(data)
        try:
            connection = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
            connection.execute("SELECT name FROM sqlite_master LIMIT 1")
        except sqlite3.Error as exc:
            raise CollectionError("Файл не является базой SQLite.") from exc
        try:
            names = [
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
                )
            ]
            tables: list[_Draft] = []
            for name in names:
                _require_table_name(name)
                info = connection.execute(f"PRAGMA table_info({_quote(name)})").fetchall()
                header = [column[1] for column in info]
                body = [list(row) for row in connection.execute(f"SELECT * FROM {_quote(name)}")]
                tables.append(_from_rows(name, header, body))
        finally:
            connection.close()
    if not tables:
        raise CollectionError("В базе нет таблиц.")
    return tables


def _from_rows(name: str, header: list[object], body: list[list[object]]) -> _Draft:
    titles: list[str] = []
    for cell in header:
        title = "" if cell is None else str(cell).strip()
        if not title:
            raise CollectionError("Пустой заголовок столбца.")
        if title in titles:
            raise CollectionError("Повторяется имя столбца.")
        titles.append(title)
    values: list[list[object]] = [[] for _title in titles]
    stored: list[tuple[object, ...]] = []
    for raw in body:
        cells = list(raw)
        if _blank(cells):
            continue
        row: list[object] = []
        for index, _title in enumerate(titles):
            cell = cells[index] if index < len(cells) else None
            value = _cell(cell)
            row.append(value)
            values[index].append(value)
        stored.append(tuple(row))
    columns = [(title, _suggest(column)) for title, column in zip(titles, values, strict=True)]
    coerced = [
        tuple(
            _coerce(value, type_name)
            for value, (_title, type_name) in zip(row, columns, strict=True)
        )
        for row in stored
    ]
    return _Draft(name, columns, coerced)


def _blank(row: list[object] | tuple[object, ...]) -> bool:
    return all(cell is None or str(cell).strip() == "" for cell in row)


def _cell(value: object) -> object:
    if value is None or isinstance(value, bool):
        if isinstance(value, bool):
            return "true" if value else "false"
        return None
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        return None if text == "" else text
    return value


def _suggest(values: list[object]) -> str:
    present = [value for value in values if value is not None and value != ""]
    if present and all(_is_bool(value) for value in present):
        return "BOOLEAN"
    if present and all(_is_int(value) for value in present):
        return "INTEGER"
    if present and all(_is_real(value) for value in present):
        return "REAL"
    if present and all(_is_date(value) for value in present):
        return "DATE"
    return "TEXT"


def _is_bool(value: object) -> bool:
    if isinstance(value, bool):
        return True
    return isinstance(value, str) and value.lower() in {"true", "false"}


def _is_date(value: object) -> bool:
    if isinstance(value, datetime | date):
        return True
    if not isinstance(value, str) or len(value) < 10:
        return False
    try:
        if len(value) == 10:
            date.fromisoformat(value)
        else:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def _is_int(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, str) and re.fullmatch(r"-?\d+", value) is not None


def _is_real(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int | float):
        return True
    return isinstance(value, str) and re.fullmatch(r"-?\d+(\.\d+)?", value) is not None


def _coerce(value: object, type_name: str) -> object:
    if value is None:
        return None
    if type_name == "INTEGER":
        return int(str(value))
    if type_name == "REAL":
        return float(str(value))
    if type_name == "BOOLEAN":
        if isinstance(value, bool):
            return 1 if value else 0
        return 1 if str(value).lower() == "true" else 0
    if type_name == "DATE":
        if isinstance(value, datetime | date):
            return value.isoformat()
        return str(value)
    return value if isinstance(value, str) else str(value)


def _lower(value: object) -> object:
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    return text.casefold()


def _write_database(path: Path, tables: list[_Draft]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    connection = sqlite3.connect(temporary)
    try:
        for table in tables:
            declared = ", ".join(
                f"{_quote(column)} {type_name}" for column, type_name in table.columns
            )
            connection.execute(f"CREATE TABLE {_quote(table.name)} ({declared})")
            if table.rows:
                placeholders = ", ".join("?" for _column in table.columns)
                connection.executemany(
                    f"INSERT INTO {_quote(table.name)} VALUES ({placeholders})",
                    table.rows,
                )
        connection.commit()
    except Exception:
        connection.close()
        temporary.unlink(missing_ok=True)
        raise
    connection.close()
    temporary.replace(path)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _mentions(statement: str, name: str) -> bool:
    return (
        re.search(rf"(?i)(?<![A-Za-z0-9_-]){re.escape(name)}(?![A-Za-z0-9_-])", statement)
        is not None
    )


def _quote_known(statement: str, names: list[str]) -> str:
    for name in sorted(set(names), key=len, reverse=True):
        statement = re.sub(
            rf'(?i)(?<![-A-Za-z0-9_"]){re.escape(name)}(?![-A-Za-z0-9_"])',
            _quote(name),
            statement,
        )
    return statement


def _statement(sql: str) -> str:
    text = sql.strip()
    if text.endswith(";"):
        text = text[:-1].strip()
    if not text or ";" in text:
        raise CollectionError("Нужен один оператор.")
    if _WRITE.search(text):
        raise CollectionError("Запрос меняет данные.")
    if _START.match(text) is None:
        raise CollectionError("Нужен читающий запрос.")
    return text


def _reject_other_tables(statement: str, base: SqlBase, table_name: str) -> None:
    for table in base.tables:
        if table.name.lower() == table_name.lower():
            continue
        if _mentions(statement, table.name):
            raise CollectionError("Запрос читает другую таблицу.")


def _view_table(table: SqlTable) -> dict[str, object]:
    return {
        "name": table.name,
        "marked": _marked(table),
        "columns": [
            {"name": column.name, "type": column.type, "description": column.description}
            for column in table.columns
        ],
        "examples": [{"question": item.question, "sql": item.sql} for item in table.examples],
    }


def _marked(table: SqlTable) -> bool:
    return bool(table.columns) and all(column.description.strip() for column in table.columns)
