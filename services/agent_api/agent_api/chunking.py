"""Рекурсивная нарезка. Длина считается переданным счётчиком токенов."""

import hashlib
from pathlib import Path
from typing import Protocol

TOKENIZER_REPO = "ai-sage/GigaChat3-702B-A36B-preview"
TOKENIZER_REVISION = "e9f2879959b171f04ddd917d1f02f6ca592877fd"
TOKENIZER_SHA256 = "3fdb3c045850a565109244ef3b89475cc2582769417647a41c46da14a3782aa5"
SEPARATORS = ("\n\n", "\n", ". ", " ")


class TokenCounter(Protocol):
    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Смещения токенов в исходной строке, без специальных токенов чата."""


class CharTokenCounter:
    """Один символ — один токен. Нужен тестам алгоритма, не боевой нарезке."""

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [(index, index + 1) for index in range(len(text))]


class GigaChatTokenCounter:
    """Токенизатор GigaChat 3 Ultra. Грузит tokenizer.json, не веса модели."""

    def __init__(self) -> None:
        from tokenizers import Tokenizer

        path = download_tokenizer()
        tokenizer = Tokenizer.from_file(path)
        tokenizer.no_padding()
        tokenizer.post_processor = None
        self._tokenizer = tokenizer
        self.source_path = path
        self.revision = TOKENIZER_REVISION

    def offsets(self, text: str) -> list[tuple[int, int]]:
        encoded = self._tokenizer.encode(text, add_special_tokens=False)
        return [(start, end) for start, end in encoded.offsets if end > start]

    def count(self, text: str) -> int:
        return len(self.offsets(text))


def download_tokenizer() -> str:
    """Скачать tokenizer.json с sha256 файла GigaChat 3 Ultra."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    candidates = (
        (TOKENIZER_REPO, TOKENIZER_REVISION),
        ("ai-sage/GigaChat3-10B-A1.8B", None),
    )
    for repo, revision in candidates:
        try:
            path = hf_hub_download(repo, "tokenizer.json", revision=revision)
        except (HfHubHTTPError, LocalEntryNotFoundError, OSError):
            continue
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest == TOKENIZER_SHA256:
            return path
    raise RuntimeError("tokenizer.json GigaChat 3 Ultra не скачан")


def chunk_text(
    text: str,
    *,
    max_tokens: int,
    overlap: int,
    counter: TokenCounter,
) -> list[str]:
    """Нарезать текст окном max_tokens. Следующий чанк захватывает overlap токенов предыдущего."""
    offsets = counter.offsets(text)
    total = len(offsets)
    if total == 0:
        return []
    if total <= max_tokens:
        return [text[offsets[0][0] : offsets[-1][1]]]

    chunks: list[str] = []
    start = 0
    while start < total:
        window_end = min(start + max_tokens, total)
        end = window_end if window_end == total else _cut(text, offsets, start, window_end)
        if end <= start:
            end = min(start + 1, total)
        chunks.append(text[offsets[start][0] : offsets[end - 1][1]])
        if end == total:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return chunks


def _cut(
    text: str,
    offsets: list[tuple[int, int]],
    start: int,
    window_end: int,
) -> int:
    start_char = offsets[start][0]
    end_char = offsets[window_end - 1][1]
    segment = text[start_char:end_char]
    for separator in SEPARATORS:
        found = segment.rfind(separator)
        if found <= 0:
            continue
        cut_char = start_char + found + len(separator)
        end = _token_index(offsets, cut_char, start, window_end)
        if start < end <= window_end:
            return end
    return window_end


def _token_index(
    offsets: list[tuple[int, int]],
    cut_char: int,
    start: int,
    window_end: int,
) -> int:
    for index in range(start + 1, window_end + 1):
        if offsets[index - 1][1] >= cut_char:
            return index
    return window_end
