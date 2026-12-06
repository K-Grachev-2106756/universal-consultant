"""Настройки шлюза из окружения. Секреты отсюда наружу не печатаются."""

import os
from dataclasses import dataclass

DEFAULT_COMPLETION_MODEL = "yandexgpt"
DEFAULT_COMPLETION_VERSION = "latest"
DEFAULT_EMBEDDING_DIMENSION = 256


@dataclass(frozen=True)
class Settings:
    """Каталог и ключ Yandex Cloud, имя модели и размерность эмбеддинга."""

    folder_id: str
    api_key: str | None
    iam_token: str | None
    completion_model: str
    completion_version: str
    embedding_dim: int | None

    @property
    def dimension(self) -> int:
        if self.embedding_dim is None:
            return DEFAULT_EMBEDDING_DIMENSION
        return self.embedding_dim

    @property
    def sends_dimension(self) -> bool:
        return self.embedding_dim is not None

    def completion_uri(self) -> str:
        return f"gpt://{self.folder_id}/{self.completion_model}/{self.completion_version}"

    @classmethod
    def from_env(cls) -> "Settings":
        raw_dim = os.environ.get("YANDEX_EMBEDDING_DIM", "").strip()
        embedding_dim = int(raw_dim) if raw_dim else None
        return cls(
            folder_id=os.environ.get("YC_FOLDER_ID", "").strip(),
            api_key=_blank_to_none(os.environ.get("YC_API_KEY")),
            iam_token=_blank_to_none(os.environ.get("YC_IAM_TOKEN")),
            completion_model=os.environ.get("YANDEX_COMPLETION_MODEL", "").strip()
            or DEFAULT_COMPLETION_MODEL,
            completion_version=os.environ.get("YANDEX_COMPLETION_VERSION", "").strip()
            or DEFAULT_COMPLETION_VERSION,
            embedding_dim=embedding_dim,
        )


def _blank_to_none(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None
