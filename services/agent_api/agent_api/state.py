"""Поля заявки: схема для промпта и обязательные аргументы инструмента."""

import re
from datetime import date

from pydantic import BaseModel, Field

from agent_api.errors import CollectionError

STATE_TYPES = frozenset({"string", "date", "time", "phone", "integer", "enum"})
TYPE_LABELS = {
    "string": "строка",
    "date": "дата ГГГГ-ММ-ДД",
    "time": "время ЧЧ:ММ",
    "phone": "телефон",
    "integer": "целое число",
    "enum": "одно из значений",
}
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_PHONE = re.compile(r"^\+?\d{10,15}$")
_INTEGER = re.compile(r"-?\d+$")
_MAX_FIELDS = 30
_MAX_TEXT = 300


class StateField(BaseModel):
    key: str = Field(description="Латинский ключ. Модель передаёт его как имя аргумента заявки.")
    label: str = Field(description="Подпись поля для человека.")
    type: str = Field(
        description=("string, date (ГГГГ-ММ-ДД), time (ЧЧ:ММ), phone, integer или enum.")
    )
    required: bool = Field(
        default=False,
        description="Пока обязательное поле пустое, инструмент заявки её не сохраняет.",
    )
    description: str = Field(default="", description="Подсказка модели, откуда брать значение.")
    options: list[str] = Field(
        default_factory=list,
        description="Допустимые значения. Нужны только при type=enum.",
    )


def normalize_fields(items: list[StateField]) -> list[StateField]:
    if len(items) > _MAX_FIELDS:
        raise CollectionError("Слишком много полей.")
    fields: list[StateField] = []
    seen: set[str] = set()
    for item in items:
        key = item.key.strip()
        label = item.label.strip()
        if not _KEY.fullmatch(key):
            raise CollectionError("Ключ поля должен быть латинским именем.")
        if key in seen:
            raise CollectionError("Такое поле уже есть.")
        if not label or len(label) > 120:
            raise CollectionError("Подпишите поле.")
        if item.type not in STATE_TYPES:
            raise CollectionError("Неизвестный тип поля.")
        description = item.description.strip()
        if len(description) > _MAX_TEXT:
            raise CollectionError("Подсказка поля слишком длинная.")
        options: list[str] = []
        if item.type == "enum":
            for option in item.options:
                text = option.strip()
                if text and text not in options:
                    options.append(text)
            if not options:
                raise CollectionError("Для списка нужны варианты.")
        seen.add(key)
        fields.append(
            StateField(
                key=key,
                label=label,
                type=item.type,
                required=item.required,
                description=description,
                options=options,
            )
        )
    return fields


def request_parameters(fields: list[StateField]) -> dict[str, object]:
    properties: dict[str, object] = {}
    required: list[str] = []
    for field in fields:
        schema: dict[str, object] = {
            "type": "integer" if field.type == "integer" else "string",
            "description": _hint(field),
        }
        if field.type == "enum":
            schema["enum"] = list(field.options)
        properties[field.key] = schema
        if field.required:
            required.append(field.key)
    return {"type": "object", "properties": properties, "required": required}


def request_description(fields: list[StateField]) -> str:
    if not fields:
        return (
            "Оформляет заявку гостя. Поля состояния ещё не заданы, поэтому вызов не создаст заявку."
        )
    lines = [
        "Оформляет заявку из полей состояния.",
        "Передавай только значения, которые гость уже сказал.",
        "Обязательные аргументы должны быть заполнены.",
        "Не вызывай, пока обязательного значения нет.",
        "Поля:",
    ]
    lines.extend(_lines(fields))
    return "\n".join(lines)


def state_block(fields: list[StateField]) -> str:
    lines = [
        "<state>",
        "Собери у гостя поля заявки. Обязательное поле бери только из его слов.",
        "Не выдумывай значения.",
        "Когда все обязательные поля известны, вызови инструмент заявки и передай их.",
        "Пока обязательного поля нет, спроси гостя и не сообщай, что заявка оформлена.",
        "Для этой заявки не переводи диалог на оператора.",
        "Поля:",
    ]
    lines.extend(_lines(fields))
    lines.append("</state>")
    return "\n".join(lines)


def accept_request(fields: list[StateField], raw: dict[str, object]) -> dict[str, object]:
    if not fields:
        return {"ok": False, "error": "Поля состояния не заданы."}
    missing: list[str] = []
    invalid: list[str] = []
    values: dict[str, str | int] = {}
    for field in fields:
        present, parsed = _parse(field, raw.get(field.key))
        if not present:
            if field.required:
                missing.append(field.key)
            continue
        if parsed is None:
            invalid.append(field.key)
        else:
            values[field.key] = parsed
    if missing or invalid:
        result: dict[str, object] = {"ok": False}
        if missing:
            result["missing"] = missing
        if invalid:
            result["invalid"] = invalid
        return result
    return {"ok": True, "values": values}


def _lines(fields: list[StateField]) -> list[str]:
    lines: list[str] = []
    for field in fields:
        mark = "обязательно" if field.required else "необязательно"
        line = f"- {field.key} ({mark}, {TYPE_LABELS[field.type]}): {field.label}"
        if field.description:
            line += f". {field.description}"
        if field.type == "enum":
            line += ". Допустимо: " + ", ".join(field.options)
        lines.append(line)
    return lines


def _hint(field: StateField) -> str:
    text = f"{field.label}. {TYPE_LABELS[field.type]}"
    if field.description:
        text += f". {field.description}"
    if field.type == "enum":
        text += ". Допустимо: " + ", ".join(field.options)
    return text


def _parse(field: StateField, value: object) -> tuple[bool, str | int | None]:
    if value is None:
        return False, None
    if field.type == "integer":
        number = _integer(value)
        if number is None and not _blank(value):
            return True, None
        if number is None:
            return False, None
        return True, number
    if not isinstance(value, str):
        return True, None
    text = value.strip()
    if not text:
        return False, None
    if field.type == "string":
        return True, text if len(text) <= _MAX_TEXT else None
    if field.type == "date":
        return True, text if _date(text) else None
    if field.type == "time":
        return True, text if _TIME.fullmatch(text) else None
    if field.type == "phone":
        phone = _phone(text)
        return True, phone if phone is not None else None
    if field.type == "enum":
        return True, text if text in field.options else None
    return True, None


def _blank(value: object) -> bool:
    return isinstance(value, str) and not value.strip()


def _integer(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and _INTEGER.fullmatch(value.strip()):
        return int(value.strip())
    return None


def _date(value: str) -> bool:
    if not _DATE.fullmatch(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _phone(value: str) -> str | None:
    compact = "".join(char for char in value if char not in " ()-")
    if not _PHONE.fullmatch(compact):
        return None
    return compact
