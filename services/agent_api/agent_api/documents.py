"""Разбор загруженного файла: txt, markdown и JSON-карточки каталога."""

import json
from dataclasses import dataclass

from agent_api.errors import CollectionError

SUPPORTED = {".txt", ".md", ".json"}


@dataclass(frozen=True)
class Document:
    name: str
    text: str


def parse_upload(filename: str, data: bytes) -> list[Document]:
    suffix = _suffix(filename)
    if suffix not in SUPPORTED:
        raise CollectionError("Поддерживаются только файлы .txt, .md и .json.")
    if suffix == ".json":
        return _parse_json(data)
    return [_text_document(filename, data)]


def ensure_size(declared: str | None, data: bytes, max_bytes: int) -> None:
    if declared is not None and declared.isdigit() and int(declared) > max_bytes:
        raise CollectionError("Файл больше допустимого размера.")
    if len(data) > max_bytes:
        raise CollectionError("Файл больше допустимого размера.")


def _suffix(filename: str) -> str:
    dot = filename.rfind(".")
    if dot < 0:
        return ""
    return filename[dot:].lower()


def _text_document(filename: str, data: bytes) -> Document:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CollectionError("Файл должен быть в кодировке UTF-8.") from exc
    if not text.strip():
        raise CollectionError("Документ пустой.")
    return Document(filename, text)


def _parse_json(data: bytes) -> list[Document]:
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CollectionError("JSON-файл не разбирается.") from exc
    cards = payload if isinstance(payload, list) else [payload]
    if not cards or not isinstance(payload, list | dict):
        raise CollectionError("JSON должен быть карточкой или списком карточек.")
    documents: list[Document] = []
    seen: set[str] = set()
    for card in cards:
        if not isinstance(card, dict):
            raise CollectionError("Карточка JSON должна быть объектом.")
        name = card.get("name")
        fulltext = card.get("fulltext")
        if not isinstance(name, str) or not name.strip():
            raise CollectionError("У карточки нет имени.")
        if not isinstance(fulltext, str) or not fulltext.strip():
            raise CollectionError("У карточки нет fulltext.")
        if name in seen:
            raise CollectionError("В одном файле повторяется имя документа.")
        seen.add(name)
        documents.append(Document(name, fulltext))
    return documents
