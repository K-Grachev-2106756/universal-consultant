"""Инструменты агента. Схема одна, обёртки две: OpenAI и нативный Yandex."""

from collections.abc import Callable
from typing import Any, Protocol, cast

from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field

from agent_api.collections import DEFAULT_SEARCH_LIMIT, DocumentHit
from agent_api.errors import CollectionError
from agent_api.state import StateField, accept_request, request_description, request_parameters
from agent_api.store import SqlColumn, ToolExample, ToolRecord, effective_tool_name, resolved_top_k

ReadTable = Callable[[str, str, str], list[dict[str, object]]]
SaveRequest = Callable[[dict[str, str | int]], str]


class Search(Protocol):
    def __call__(
        self,
        collection: str,
        query: str,
        limit: int | None = None,
    ) -> list[DocumentHit]: ...


class TableSource(Protocol):
    def columns(self, base: str, table: str) -> list[SqlColumn]: ...

    def read(self, base: str, table: str, sql: str) -> list[dict[str, object]]: ...


class SearchArgs(BaseModel):
    user_query: str = Field(description="Текст запроса к базе знаний")


class SqlArgs(BaseModel):
    sql: str = Field(description="Один читающий SQL-запрос к этой таблице")


def _end_dialog() -> dict[str, str]:
    return {"flag": "ended"}


def _call_operator() -> dict[str, str]:
    return {"flag": "operator"}


def _parameterless(
    func: Callable[[], dict[str, str]],
    name: str,
    description: str,
) -> StructuredTool:
    return StructuredTool.from_function(
        func,
        name=name,
        description=description,
        args_schema={"type": "object", "properties": {}},
    )


END_DIALOG = _parameterless(
    _end_dialog,
    "end_dialog",
    (
        "Завершает диалог. Вызывай только когда запрос клиента уже закрыт: "
        "ответ дан, клиент подтвердил, что больше ничего не нужно, он благодарит или прощается. "
        "Не вызывай, если запрос ещё не выполнен. "
        "Не вызывай вместо call_operator, когда нужного действия нет среди инструментов."
    ),
)
CALL_OPERATOR = _parameterless(
    _call_operator,
    "call_operator",
    (
        "Переводит клиента на человека-оператора. "
        "Вызывай обязательно, если запрос клиента нельзя выполнить имеющимися инструментами. "
        "В том числе когда нужно активное действие, а среди функций нет инструмента, "
        "который это действие совершает: запись, отмена, оплата, изменение заказа. "
        "Не сообщай клиенту, что действие уже сделано: сразу вызывай этот инструмент."
    ),
)


def knowledge_search_description(
    collection: str, about: str, top_k: int = DEFAULT_SEARCH_LIMIT
) -> str:
    contents = about.strip()
    text = (
        "Ищет документы в базе знаний и возвращает их полные тексты. "
        "Вызывай перед ответом на вопрос клиента, если ответ может опираться на эти документы. "
        "В ответе обязательно ссылайся на найденную информацию "
        "и не добавляй факты, которых в ней нет. "
        f"Коллекция: {collection}."
    )
    if contents:
        text += f" Описание содержания: {contents}."
    text += f" Верни не больше {top_k} документов."
    return text


def make_knowledge_search(
    collection: str,
    search: Search,
    name: str,
    about: str = "",
    top_k: int | None = None,
    description: str = "",
) -> StructuredTool:
    limit = resolved_top_k(top_k)

    def search_knowledge(user_query: str) -> list[str]:
        return [hit.text for hit in search(collection, user_query, limit)]

    text = description.strip() or knowledge_search_description(collection, about, limit)
    return StructuredTool.from_function(
        search_knowledge,
        name=name,
        description=text,
        args_schema=SearchArgs,
    )


def table_query_description(table: str, columns: list[SqlColumn]) -> str:
    lines = [f"Читает строки только таблицы {table}.", "Столбцы:"]
    for column in columns:
        lines.append(f"- {column.name} ({column.type}): {column.description}")
    return "\n".join(lines)


def make_table_query(
    base: str,
    table: str,
    read: ReadTable,
    name: str,
    description: str,
) -> StructuredTool:
    def query_table(sql: str) -> list[dict[str, object]]:
        if not sql.strip():
            raise CollectionError("Запрос пустой.")
        return read(base, table, sql)

    return StructuredTool.from_function(
        query_table,
        name=name,
        description=description,
        args_schema=SqlArgs,
    )


def make_create_request(
    tool_id: str,
    fields: list[StateField],
    save: SaveRequest,
    description: str = "",
    name: str = "",
) -> StructuredTool:
    def create_request(**values: object) -> dict[str, object]:
        outcome = accept_request(fields, values)
        if outcome.get("ok") is not True:
            return outcome
        stored = outcome["values"]
        if not isinstance(stored, dict):
            return {"ok": False, "error": "Поля состояния не заданы."}
        request_id = save(cast(dict[str, str | int], stored))
        return {"ok": True, "request_id": request_id, "values": stored}

    return StructuredTool.from_function(
        create_request,
        name=name or f"create_request_{tool_id[:8]}",
        description=description.strip() or request_description(fields),
        args_schema=request_parameters(fields),
    )


def build_tools(
    records: list[ToolRecord],
    search: Search,
    descriptions: dict[str, str] | None = None,
    tables: TableSource | None = None,
    state_fields: list[StateField] | None = None,
    save_request: SaveRequest | None = None,
) -> list[StructuredTool]:
    known = descriptions or {}
    fields = state_fields or []
    tools: list[StructuredTool] = []
    for record in records:
        called = effective_tool_name(record.kind, record.id, record.name)
        if record.kind == "end_dialog":
            base = record.description.strip() or END_DIALOG.description
            tools.append(
                _presented(END_DIALOG, called, _with_examples(base, record.kind, record.examples))
            )
        elif record.kind == "call_operator":
            base = record.description.strip() or CALL_OPERATOR.description
            tools.append(
                _presented(
                    CALL_OPERATOR,
                    called,
                    _with_examples(base, record.kind, record.examples),
                )
            )
        elif record.kind == "knowledge_search" and record.collection:
            limit = resolved_top_k(record.top_k)
            about = known.get(record.collection, "")
            base = record.description.strip() or knowledge_search_description(
                record.collection,
                about,
                limit,
            )
            tools.append(
                make_knowledge_search(
                    record.collection,
                    search,
                    called,
                    about,
                    limit,
                    _with_examples(base, "knowledge_search", record.examples),
                )
            )
        elif record.kind == "create_request" and save_request is not None:
            used = list(record.fields) if record.fields else list(fields)
            base = record.description.strip() or request_description(used)
            tools.append(
                make_create_request(
                    record.id,
                    used,
                    save_request,
                    _with_examples(base, "create_request", record.examples),
                    called,
                )
            )
        elif record.kind == "text2sql" and record.sql_base and record.table and tables is not None:
            samples = list(record.examples)
            base = record.description.strip() or table_query_description(
                record.table,
                tables.columns(record.sql_base, record.table),
            )
            tools.append(
                make_table_query(
                    record.sql_base,
                    record.table,
                    tables.read,
                    called,
                    _with_examples(base, "text2sql", samples),
                )
            )
    return tools


def default_description(
    kind: str,
    *,
    collection: str = "",
    about: str = "",
    table: str = "",
    columns: list[SqlColumn] | None = None,
    examples: list[ToolExample] | None = None,
    fields: list[StateField] | None = None,
    top_k: int | None = None,
) -> str:
    if kind == "end_dialog":
        base = END_DIALOG.description
    elif kind == "call_operator":
        base = CALL_OPERATOR.description
    elif kind == "knowledge_search":
        base = knowledge_search_description(
            collection or "коллекция",
            about,
            resolved_top_k(top_k),
        )
    elif kind == "text2sql":
        base = table_query_description(table or "таблица", list(columns or []))
    elif kind == "create_request":
        base = request_description(list(fields or []))
    else:
        base = ""
    return _with_examples(base, kind, list(examples or []))


def _presented(tool: StructuredTool, name: str, description: str) -> StructuredTool:
    updates: dict[str, str] = {}
    if name and name != tool.name:
        updates["name"] = name
    text = description.strip()
    if text and text != tool.description:
        updates["description"] = text
    if not updates:
        return tool
    return tool.model_copy(update=updates)


def _with_examples(text: str, kind: str, examples: list[ToolExample]) -> str:
    pending = [
        item for item in examples if item.question.strip() and item.question.strip() not in text
    ]
    if not pending:
        return text
    return text.rstrip() + "\n" + "\n".join(_example_lines(kind, pending))


def _example_lines(kind: str, examples: list[ToolExample]) -> list[str]:
    lines = ["Примеры:"]
    for item in examples:
        lines.append(f"Вопрос: {item.question.strip()}")
        if kind == "text2sql":
            lines.append(f"Запрос: {item.arguments.get('sql', '').strip()}")
            continue
        rendered = ", ".join(
            f"{name}={value.strip()}" for name, value in item.arguments.items() if value.strip()
        )
        lines.append(f"Вызов: {rendered}")
    return lines


def envelopes(tool: StructuredTool) -> tuple[dict[str, Any], dict[str, Any]]:
    openai = convert_to_openai_tool(tool)
    return openai, {"function": openai["function"]}
