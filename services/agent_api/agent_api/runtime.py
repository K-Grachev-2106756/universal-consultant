"""Сборка боевого сервиса. Тесты передают свои зависимости и этот модуль не трогают."""

import os
from pathlib import Path

from qdrant_client import QdrantClient

from agent_api.chunking import GigaChatTokenCounter
from agent_api.collections import CollectionService
from agent_api.gateway import HttpGateway
from agent_api.store import SettingsStore

DEFAULT_MAX_UPLOAD_BYTES = 20 * 1024 * 1024


def build_service() -> CollectionService:
    settings_path = Path(os.environ.get("AGENT_SETTINGS_PATH", "/var/lib/agent-api/settings.json"))
    max_upload = int(os.environ.get("MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)))
    return CollectionService(
        qdrant=QdrantClient(url=os.environ.get("QDRANT_URL", "http://qdrant:6333")),
        gateway=HttpGateway(os.environ.get("GATEWAY_URL", "http://yandex-gateway:8080")),
        store=SettingsStore(settings_path),
        counter=GigaChatTokenCounter(),
        max_upload_bytes=max_upload,
    )
