"""Подсказка SQL по вопросу оператора. В ход агента этот вызов не входит."""

import re
from typing import Protocol

from agent_api.errors import CollectionError
from agent_api.store import SqlTable

_SYSTEM = (
    "Верни только один читающий SQL-запрос, без пояснений и без кавычек вокруг него. "
    "Каждая строка таблицы независима. "
    "Условие IN отбирает строку, если подошло любое из значений. "
    "Если вопрос требует совпадения по всем перечисленным значениям, "
    "сгруппируй строки и проверь их число."
)
_FENCE = re.compile(r"```(?:sql)?\s*([\s\S]*?)```", re.IGNORECASE)
_STATEMENT = re.compile(r"(?is)\b(?:select|with)\b[\s\S]*")


class Completer(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> str: ...


def suggest_sql(gateway: Completer, table: SqlTable, question: str) -> str:
    text = question.strip()
    if not text:
        raise CollectionError("Напишите вопрос.")
    lines = [f"Таблица {table.name}.", "Столбцы:"]
    for column in table.columns:
        lines.append(f"- {column.name} ({column.type}): {column.description}")
    if table.examples:
        lines.append("Уже принятые примеры:")
        for item in table.examples:
            lines.append(f"Вопрос: {item.question}")
            lines.append(f"Запрос: {item.sql}")
    lines.append(f"Вопрос: {text}")
    raw = gateway.complete(
        [
            {"role": "system", "text": _SYSTEM},
            {"role": "user", "text": "\n".join(lines)},
        ],
        temperature=0,
        max_tokens=500,
    )
    return _sql_only(raw)


def _sql_only(raw: str) -> str:
    text = raw.strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    found = _STATEMENT.search(text)
    statement = (found.group(0) if found else text).strip()
    statement = statement.split("\n\n", 1)[0].strip().rstrip(";").strip()
    if not statement:
        raise CollectionError("Модель не составила запрос.")
    return statement
