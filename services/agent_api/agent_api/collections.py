"""Коллекции Qdrant: гиперпараметры, загрузка чанков и поиск без пересортировки."""

import re
import uuid
from dataclasses import dataclass
from typing import Protocol

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    HnswConfigDiff,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Range,
    VectorParams,
)

from agent_api.chunking import TokenCounter, chunk_text
from agent_api.documents import Document, ensure_size, parse_upload
from agent_api.errors import CollectionError
from agent_api.sql_tables import SqlCatalog
from agent_api.state import StateField
from agent_api.store import (
    CollectionRecord,
    SettingsStore,
    ToolExample,
    ToolRecord,
    clean_tool_examples,
)

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,255}$")
DISTANCES = {
    "cosine": Distance.COSINE,
    "euclid": Distance.EUCLID,
    "dot": Distance.DOT,
}
DEFAULT_DISTANCE = "cosine"
DEFAULT_HNSW_M = 16
DEFAULT_EF_CONSTRUCT = 100
DEFAULT_MAX_TOKENS = 512
DEFAULT_OVERLAP = 64
DEFAULT_SEARCH_LIMIT = 5
MAX_SEARCH_LIMIT = 50
CHUNK_SCAN_LIMIT = 200
POINT_NAMESPACE = uuid.UUID("6c0b5a3e-1c3a-4f0a-9e2d-7b6a1d4c8e21")


class Embedder(Protocol):
    def embedding_dimension(self) -> int: ...

    def embed_document(self, text: str) -> list[float]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> str: ...


@dataclass(frozen=True)
class CollectionInfo:
    name: str
    vector_size: int
    distance: str
    hnsw_m: int
    hnsw_ef_construct: int
    max_tokens: int
    overlap: int
    points_count: int
    description: str


@dataclass(frozen=True)
class DocumentHit:
    document_name: str
    text: str


@dataclass(frozen=True)
class UploadOutcome:
    documents: list[str]
    chunks: int


class CollectionService:
    def __init__(
        self,
        qdrant: QdrantClient,
        gateway: Embedder,
        store: SettingsStore,
        counter: TokenCounter,
        max_upload_bytes: int,
    ) -> None:
        self.qdrant = qdrant
        self.gateway = gateway
        self.store = store
        self.counter = counter
        self.max_upload_bytes = max_upload_bytes

    def list_collections(self) -> list[CollectionInfo]:
        names = [item.name for item in self.qdrant.get_collections().collections]
        return [self._info(name) for name in sorted(names)]

    def create(
        self,
        name: str,
        distance: str | None = None,
        hnsw_m: int | None = None,
        hnsw_ef_construct: int | None = None,
        max_tokens: int | None = None,
        overlap: int | None = None,
    ) -> CollectionInfo:
        self._validate_name(name)
        if self._exists(name):
            raise CollectionError("Коллекция с таким именем уже есть.")
        resolved_distance = distance or DEFAULT_DISTANCE
        if resolved_distance not in DISTANCES:
            raise CollectionError("Расстояние должно быть cosine, euclid или dot.")
        resolved_m = DEFAULT_HNSW_M if hnsw_m is None else hnsw_m
        resolved_ef = DEFAULT_EF_CONSTRUCT if hnsw_ef_construct is None else hnsw_ef_construct
        self._validate_hnsw(resolved_m, resolved_ef)
        resolved_max = DEFAULT_MAX_TOKENS if max_tokens is None else max_tokens
        resolved_overlap = DEFAULT_OVERLAP if overlap is None else overlap
        _validate_chunking(resolved_max, resolved_overlap)
        size = self.gateway.embedding_dimension()
        self.qdrant.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=size, distance=DISTANCES[resolved_distance]),
            hnsw_config=HnswConfigDiff(m=resolved_m, ef_construct=resolved_ef),
        )
        self.qdrant.create_payload_index(
            collection_name=name,
            field_name="document_name",
            field_schema=PayloadSchemaType.KEYWORD,
        )
        self.store.set_chunking(name, resolved_max, resolved_overlap)
        self.store.set_index(name, resolved_distance, resolved_m, resolved_ef)
        return self._info(name)

    def update_description(self, name: str, description: str) -> CollectionInfo:
        if not self._exists(name):
            raise CollectionError("Коллекция не найдена.")
        self.store.set_description(name, description)
        return self._info(name)

    def delete(self, name: str) -> None:
        if not self._exists(name):
            raise CollectionError("Коллекция не найдена.")
        self.qdrant.delete_collection(name)
        self.store.drop_collection(name)

    def list_tools(self, agent_id: str | None = None) -> list[ToolRecord]:
        return self.store.list_tools(agent_id)

    def add_tool(
        self,
        kind: str,
        collection: str | None = None,
        agent_id: str | None = None,
        *,
        sql_base: str | None = None,
        table: str | None = None,
        description: str = "",
        top_k: int | None = None,
        examples: list[ToolExample] | None = None,
        fields: list[StateField] | None = None,
        function_name: str = "",
    ) -> ToolRecord:
        if kind == "knowledge_search" and (not collection or not self._exists(collection)):
            raise CollectionError("Коллекция не найдена.")
        checked = self._checked_examples(kind, examples, sql_base, table)
        if kind == "text2sql":
            return self.store.add_tool(
                kind,
                collection,
                agent_id,
                sql_base=sql_base,
                table=table,
                description=description,
                examples=checked,
                function_name=function_name,
            )
        saved = collection if kind == "knowledge_search" else None
        return self.store.add_tool(
            kind,
            saved,
            agent_id,
            description=description,
            top_k=top_k,
            examples=checked,
            fields=fields,
            function_name=function_name,
        )

    def update_tool(
        self,
        tool_id: str,
        agent_id: str | None = None,
        *,
        description: str = "",
        top_k: int | None = None,
        examples: list[ToolExample] | None = None,
        fields: list[StateField] | None = None,
        collection: str | None = None,
        sql_base: str | None = None,
        table: str | None = None,
        function_name: str | None = None,
    ) -> ToolRecord:
        current = next(
            (item for item in self.store.list_tools(agent_id) if item.id == tool_id),
            None,
        )
        if current is None:
            raise CollectionError("Инструмент не найден.")
        if current.kind == "knowledge_search":
            name = collection or current.collection
            if not name or not self._exists(name):
                raise CollectionError("Коллекция не найдена.")
            collection = name
        base = sql_base or current.sql_base
        table_name = table or current.table
        checked = (
            None
            if examples is None
            else self._checked_examples(current.kind, examples, base, table_name)
        )
        return self.store.update_tool(
            tool_id,
            agent_id,
            description=description,
            top_k=top_k,
            examples=checked,
            fields=fields,
            collection=collection,
            sql_base=sql_base,
            table=table,
            function_name=function_name,
        )

    def _checked_examples(
        self,
        kind: str,
        examples: list[ToolExample] | None,
        sql_base: str | None,
        table: str | None,
    ) -> list[ToolExample]:
        cleaned = clean_tool_examples(kind, examples)
        if kind == "text2sql" and cleaned:
            if not sql_base or not table:
                raise CollectionError("Нужна база и таблица.")
            catalog = SqlCatalog(self.store)
            for item in cleaned:
                catalog.check_sql(sql_base, table, item.arguments["sql"])
        return cleaned

    def remove_tool(self, tool_id: str, agent_id: str | None = None) -> None:
        self.store.remove_tool(tool_id, agent_id)

    def selected(self, agent_id: str | None = None) -> str | None:
        name = self.store.rag_of(agent_id)
        if name and not self._exists(name):
            self.store.set_rag(None, agent_id)
            return None
        return name

    def select(self, name: str, agent_id: str | None = None) -> None:
        if not self._exists(name):
            raise CollectionError("Коллекция не найдена.")
        self.store.set_rag(name, agent_id)

    def update_chunking(self, name: str, max_tokens: int, overlap: int) -> CollectionInfo:
        if not self._exists(name):
            raise CollectionError("Коллекция не найдена.")
        _validate_chunking(max_tokens, overlap)
        self.store.set_chunking(name, max_tokens, overlap)
        return self._info(name)

    def upload(
        self,
        name: str,
        filename: str,
        data: bytes,
        declared_length: str | None,
    ) -> UploadOutcome:
        if not self._exists(name):
            raise CollectionError("Коллекция не найдена.")
        ensure_size(declared_length, data, self.max_upload_bytes)
        documents = parse_upload(filename, data)
        chunking = self._chunking(name)
        prepared = self._chunk_documents(documents, chunking)
        vectors = self._embed_documents(prepared)
        self._replace_documents(name, prepared, vectors)
        return UploadOutcome(
            documents=[document.name for document in documents],
            chunks=sum(len(chunks) for _name, _parent, chunks in prepared),
        )

    def list_documents(self, name: str) -> list[str]:
        if not self._exists(name):
            raise CollectionError("Коллекция не найдена.")
        names = {
            str(payload.get("document_name", ""))
            for payload in self._payloads(name)
            if payload.get("document_name")
        }
        return sorted(names)

    def delete_document(self, name: str, document_name: str) -> None:
        if not self._exists(name):
            raise CollectionError("Коллекция не найдена.")
        if document_name not in self.list_documents(name):
            raise CollectionError("Документ не найден.")
        self.qdrant.delete(
            collection_name=name,
            points_selector=Filter(
                must=[FieldCondition(key="document_name", match=MatchValue(value=document_name))]
            ),
        )

    def search(self, name: str, query: str, limit: int | None = None) -> list[DocumentHit]:
        if not query.strip():
            raise CollectionError("Запрос пустой.")
        resolved = DEFAULT_SEARCH_LIMIT if limit is None else limit
        if (
            isinstance(resolved, bool)
            or not isinstance(resolved, int)
            or not 1 <= resolved <= MAX_SEARCH_LIMIT
        ):
            raise CollectionError("Предел поиска должен быть от 1 до 50.")
        if not self._exists(name):
            raise CollectionError("Коллекция не найдена.")
        vector = self.gateway.embed_query(query)
        found = self.qdrant.query_points(
            collection_name=name,
            query=vector,
            limit=CHUNK_SCAN_LIMIT,
            with_payload=True,
        )
        names: list[str] = []
        seen: set[str] = set()
        for point in found.points:
            document_name = str((point.payload or {}).get("document_name", ""))
            if not document_name or document_name in seen:
                continue
            seen.add(document_name)
            names.append(document_name)
            if len(names) == resolved:
                break
        hits: list[DocumentHit] = []
        for document_name in names:
            parent = self._parent_text(name, document_name)
            if parent is None:
                continue
            hits.append(DocumentHit(document_name=document_name, text=parent))
        return hits

    def _chunk_documents(
        self,
        documents: list[Document],
        chunking: CollectionRecord,
    ) -> list[tuple[str, str, list[str]]]:
        prepared: list[tuple[str, str, list[str]]] = []
        for document in documents:
            chunks = chunk_text(
                document.text,
                max_tokens=chunking.max_tokens,
                overlap=chunking.overlap,
                counter=self.counter,
            )
            if not chunks:
                raise CollectionError("Документ пустой.")
            prepared.append((document.name, document.text, chunks))
        return prepared

    def _embed_documents(
        self,
        prepared: list[tuple[str, str, list[str]]],
    ) -> list[list[list[float]]]:
        vectors: list[list[list[float]]] = []
        for _name, _parent, chunks in prepared:
            document_vectors: list[list[float]] = []
            for chunk in chunks:
                document_vectors.append(self.gateway.embed_document(chunk))
            vectors.append(document_vectors)
        return vectors

    def _replace_documents(
        self,
        collection: str,
        prepared: list[tuple[str, str, list[str]]],
        vectors: list[list[list[float]]],
    ) -> None:
        for (document_name, parent_text, chunks), document_vectors in zip(
            prepared, vectors, strict=True
        ):
            points = []
            for index, (chunk, vector) in enumerate(zip(chunks, document_vectors, strict=True)):
                payload = {
                    "text": chunk,
                    "document_name": document_name,
                    "chunk_index": index,
                    "token_count": len(self.counter.offsets(chunk)),
                }
                if index == 0:
                    payload["parent_text"] = parent_text
                points.append(
                    PointStruct(
                        id=_point_id(collection, document_name, index),
                        vector=vector,
                        payload=payload,
                    )
                )
            self.qdrant.upsert(collection_name=collection, points=points)
            self.qdrant.delete(
                collection_name=collection,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_name",
                            match=MatchValue(value=document_name),
                        ),
                        FieldCondition(
                            key="chunk_index",
                            range=Range(gt=len(chunks) - 1),
                        ),
                    ]
                ),
            )

    def _info(self, name: str) -> CollectionInfo:
        info = self.qdrant.get_collection(name)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            vectors = next(iter(vectors.values()))
        record = self._record(name)
        counted = self.qdrant.count(name, exact=True)
        return CollectionInfo(
            name=name,
            vector_size=int(vectors.size),
            distance=record.distance,
            hnsw_m=record.hnsw_m,
            hnsw_ef_construct=record.hnsw_ef_construct,
            max_tokens=record.max_tokens,
            overlap=record.overlap,
            points_count=int(counted.count),
            description=record.description,
        )

    def _record(self, name: str) -> CollectionRecord:
        current = self.store.get_collection(name)
        if current is None:
            self.store.set_chunking(name, DEFAULT_MAX_TOKENS, DEFAULT_OVERLAP)
            current = CollectionRecord()
        return current

    def _chunking(self, name: str) -> CollectionRecord:
        return self._record(name)

    def _parent_text(self, collection: str, document_name: str) -> str | None:
        points, _offset = self.qdrant.scroll(
            collection_name=collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="document_name", match=MatchValue(value=document_name)),
                    FieldCondition(key="chunk_index", match=MatchValue(value=0)),
                ]
            ),
            limit=1,
            with_payload=True,
        )
        if not points:
            return None
        parent = (points[0].payload or {}).get("parent_text")
        if parent is None:
            return None
        return str(parent)

    def _payloads(self, name: str) -> list[dict]:
        payloads: list[dict] = []
        offset = None
        while True:
            points, offset = self.qdrant.scroll(
                collection_name=name,
                limit=128,
                offset=offset,
                with_payload=True,
            )
            payloads.extend(point.payload or {} for point in points)
            if offset is None:
                break
        return payloads

    def _exists(self, name: str) -> bool:
        return bool(self.qdrant.collection_exists(name))

    def _validate_name(self, name: str) -> None:
        if not NAME_RE.fullmatch(name):
            raise CollectionError("Имя коллекции может содержать латиницу, цифры, _ и -.")

    def _validate_hnsw(self, hnsw_m: int, ef_construct: int) -> None:
        if isinstance(hnsw_m, bool) or not isinstance(hnsw_m, int) or hnsw_m < 4:
            raise CollectionError("m должен быть целым не меньше 4.")
        if isinstance(ef_construct, bool) or not isinstance(ef_construct, int) or ef_construct < 4:
            raise CollectionError("ef_construct должен быть целым не меньше 4.")


def _validate_chunking(max_tokens: int, overlap: int) -> None:
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise CollectionError("max_tokens должен быть целым не меньше 1.")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 0:
        raise CollectionError("overlap должен быть целым не меньше 0.")
    if overlap >= max_tokens:
        raise CollectionError("overlap должен быть меньше max_tokens.")


def _point_id(collection: str, document_name: str, index: int) -> str:
    return str(uuid.uuid5(POINT_NAMESPACE, f"{collection}\0{document_name}\0{index}"))
