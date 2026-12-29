"""Маршруты настройки агента. Браузер ходит только сюда."""

from typing import Annotated

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from agent_api.access_log import configure_logging, install_access_log
from agent_api.collections import CollectionInfo, CollectionService, DocumentHit, UploadOutcome
from agent_api.errors import CollectionError, PromptError, RunError
from agent_api.prompt import BUILTIN_IVR_PROMPT, revise_description, revise_prompts, save_prompt
from agent_api.run import run_agent
from agent_api.sql_tables import SqlCatalog
from agent_api.state import StateField, normalize_fields
from agent_api.store import (
    GenerationSettings,
    RequestRecord,
    SqlExample,
    ToolExample,
    ToolRecord,
    clean_tool_examples,
)
from agent_api.tools import default_description


class CreateCollection(BaseModel):
    name: str
    distance: str | None = None
    hnsw_m: int | None = None
    hnsw_ef_construct: int | None = None
    max_tokens: int | None = None
    overlap: int | None = None


class ChunkingUpdate(BaseModel):
    max_tokens: int
    overlap: int


class DescriptionUpdate(BaseModel):
    description: str


class SelectCollection(BaseModel):
    name: str


class SearchRequest(BaseModel):
    query: str
    limit: int | None = None


class SelectedCollection(BaseModel):
    name: str | None


class StateFieldIn(BaseModel):
    key: str = ""
    label: str = ""
    type: str = ""
    required: bool = False
    description: str = ""
    options: list[str] = []


class ToolExampleIn(BaseModel):
    question: str = ""
    arguments: dict[str, str] = {}


class CreateTool(BaseModel):
    kind: str
    collection: str | None = None
    sql_base: str | None = None
    table: str | None = None
    description: str = ""
    top_k: int | None = None
    examples: list[ToolExampleIn] | None = None
    fields: list[StateFieldIn] | None = None
    name: str = ""


class UpdateTool(BaseModel):
    description: str = ""
    top_k: int | None = None
    examples: list[ToolExampleIn] | None = None
    fields: list[StateFieldIn] | None = None
    collection: str | None = None
    sql_base: str | None = None
    table: str | None = None
    name: str | None = None


class ToolPreviewIn(BaseModel):
    kind: str
    collection: str | None = None
    sql_base: str | None = None
    table: str | None = None
    top_k: int | None = None
    examples: list[ToolExampleIn] = []
    fields: list[StateFieldIn] = []


class ImproveDescription(BaseModel):
    description: str = ""
    conditions: str | None = None


class StateUpdate(BaseModel):
    fields: list[StateFieldIn] = []


class StateView(BaseModel):
    fields: list[StateField]


class RequestView(BaseModel):
    requests: list[RequestRecord]


class ColumnAnnotation(BaseModel):
    type: str
    description: str


class SqlQuery(BaseModel):
    sql: str = ""


class SqlExampleIn(BaseModel):
    question: str = ""
    sql: str = ""


class SqlExamplesIn(BaseModel):
    examples: list[SqlExampleIn] = []


class SqlExampleQuestion(BaseModel):
    question: str = ""
    examples: list[SqlExampleIn] = []


class ConfirmPrompt(BaseModel):
    prompt: str = ""
    chat: str = ""
    ivr: str = ""
    conditions: str | None = None


class RunMessage(BaseModel):
    role: str
    text: str = ""


class RunRequest(BaseModel):
    messages: list[RunMessage] = []
    channel: str = "chat"


class CreateAgent(BaseModel):
    name: str = ""


class AgentSummary(BaseModel):
    id: str
    name: str


def create_app(service: CollectionService) -> FastAPI:
    app = FastAPI(title="Agent API")
    install_access_log(app)
    app.state.service = service

    @app.exception_handler(CollectionError)
    def collection_error(_request: Request, exc: CollectionError):
        return _error(str(exc))

    @app.exception_handler(PromptError)
    def prompt_error(_request: Request, exc: PromptError):
        return _error(str(exc))

    @app.exception_handler(RunError)
    def run_error(_request: Request, exc: RunError):
        return _error(str(exc))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/collections")
    def list_collections() -> list[CollectionInfo]:
        return service.list_collections()

    @app.post("/collections")
    def create_collection(body: CreateCollection) -> CollectionInfo:
        return service.create(
            body.name,
            distance=body.distance,
            hnsw_m=body.hnsw_m,
            hnsw_ef_construct=body.hnsw_ef_construct,
            max_tokens=body.max_tokens,
            overlap=body.overlap,
        )

    @app.delete("/collections/{name}")
    def delete_collection(name: str) -> dict[str, str]:
        service.delete(name)
        return {"status": "deleted"}

    @app.put("/collections/{name}/chunking")
    def update_chunking(name: str, body: ChunkingUpdate) -> CollectionInfo:
        return service.update_chunking(name, body.max_tokens, body.overlap)

    @app.put("/collections/{name}/description")
    def update_description(name: str, body: DescriptionUpdate) -> CollectionInfo:
        return service.update_description(name, body.description)

    @app.get("/agents")
    def list_agents() -> list[AgentSummary]:
        return [AgentSummary(id=item.id, name=item.name) for item in service.store.list_agents()]

    @app.post("/agents")
    def create_agent(body: CreateAgent) -> AgentSummary:
        agent = service.store.create_agent(body.name)
        return AgentSummary(id=agent.id, name=agent.name)

    @app.put("/agents/{agent_id}")
    def rename_agent(agent_id: str, body: CreateAgent) -> AgentSummary:
        agent = service.store.rename_agent(agent_id, body.name)
        return AgentSummary(id=agent.id, name=agent.name)

    @app.delete("/agents/{agent_id}")
    def delete_agent(agent_id: str) -> dict[str, str]:
        service.store.delete_agent(agent_id)
        return {"status": "deleted"}

    @app.get("/agent/rag-collection")
    def get_selected(request: Request) -> SelectedCollection:
        return SelectedCollection(name=service.selected(_agent_id(request)))

    @app.put("/agent/rag-collection")
    def select_collection(body: SelectCollection, request: Request) -> SelectedCollection:
        agent_id = _agent_id(request)
        service.select(body.name, agent_id)
        return SelectedCollection(name=body.name)

    @app.get("/agent/prompt")
    def get_prompt(request: Request) -> dict[str, str]:
        return service.store.prompts(_agent_id(request))

    @app.post("/agent/prompt")
    def confirm_prompt(body: ConfirmPrompt, request: Request) -> dict[str, str]:
        agent_id = _agent_id(request)
        chat = body.chat.strip() or body.prompt.strip()
        if "ivr" in body.model_fields_set:
            return service.store.confirm_prompts(chat, body.ivr, agent_id)
        save_prompt(service.store, chat, agent_id)
        return service.store.prompts(agent_id)

    @app.post("/agent/prompt/improve")
    def improve_prompt(body: ConfirmPrompt) -> dict[str, str]:
        chat = body.chat.strip() or body.prompt.strip()
        ivr = body.ivr if "ivr" in body.model_fields_set else BUILTIN_IVR_PROMPT
        revised_chat, revised_ivr = revise_prompts(service.gateway, chat, ivr, body.conditions)
        return {"chat": revised_chat, "ivr": revised_ivr, "prompt": revised_chat}

    @app.get("/agent/generation")
    def get_generation(request: Request) -> GenerationSettings:
        return service.store.generation_of(_agent_id(request))

    @app.put("/agent/generation")
    def put_generation(body: GenerationSettings, request: Request) -> GenerationSettings:
        return service.store.save_generation(body, _agent_id(request))

    @app.post("/agent/run")
    def run_turn(body: RunRequest, request: Request) -> dict[str, object]:
        return run_agent(
            service,
            [item.model_dump() for item in body.messages],
            _agent_id(request),
            body.channel,
        )

    @app.get("/agent/state")
    def get_state(request: Request) -> StateView:
        return StateView(fields=service.store.list_state(_agent_id(request)))

    @app.put("/agent/state")
    def put_state(body: StateUpdate, request: Request) -> StateView:
        fields = [StateField.model_validate(item.model_dump()) for item in body.fields]
        return StateView(fields=service.store.save_state(fields, _agent_id(request)))

    @app.get("/agent/requests")
    def list_requests(request: Request) -> RequestView:
        return RequestView(requests=service.store.list_requests(_agent_id(request)))

    @app.get("/agent/tools")
    def list_tools(request: Request) -> list[ToolRecord]:
        return service.list_tools(_agent_id(request))

    @app.post("/agent/tools/preview")
    def preview_tool(body: ToolPreviewIn) -> dict[str, str]:
        return {"description": _preview_description(service, body)}

    @app.post("/agent/tools/improve")
    def improve_tool(body: ImproveDescription) -> dict[str, str]:
        return {
            "description": revise_description(service.gateway, body.description, body.conditions)
        }

    @app.post("/agent/tools")
    def create_tool(body: CreateTool, request: Request) -> ToolRecord:
        return service.add_tool(
            body.kind,
            body.collection,
            _agent_id(request),
            sql_base=body.sql_base,
            table=body.table,
            description=body.description,
            top_k=body.top_k,
            examples=_examples(body.examples),
            fields=_fields(body.fields),
            function_name=body.name,
        )

    @app.put("/agent/tools/{tool_id}")
    def update_tool(tool_id: str, body: UpdateTool, request: Request) -> ToolRecord:
        return service.update_tool(
            tool_id,
            _agent_id(request),
            description=body.description,
            top_k=body.top_k,
            examples=_examples(body.examples),
            fields=_fields(body.fields),
            collection=body.collection,
            sql_base=body.sql_base,
            table=body.table,
            function_name=body.name,
        )

    @app.delete("/agent/tools/{tool_id}")
    def delete_tool(tool_id: str, request: Request) -> dict[str, str]:
        service.remove_tool(tool_id, _agent_id(request))
        return {"status": "deleted"}

    @app.get("/sql-bases")
    def list_sql_bases() -> list[dict[str, object]]:
        return SqlCatalog(service.store).list_views()

    @app.post("/sql-bases")
    async def create_sql_base(
        name: Annotated[str, Form()],
        files: Annotated[list[UploadFile], File()],
        separator: Annotated[str, Form()] = "",
    ) -> dict[str, object]:
        payloads = [(item.filename or "", await item.read()) for item in files]
        return SqlCatalog(service.store).create(name, payloads, separator or None)

    @app.put("/sql-bases/{base}/tables/{table}/columns/{column}")
    def save_sql_column(
        base: str,
        table: str,
        column: str,
        body: ColumnAnnotation,
    ) -> dict[str, object]:
        return SqlCatalog(service.store).save_column(
            base, table, column, body.type, body.description
        )

    @app.put("/sql-bases/{base}/tables/{table}/examples")
    def save_sql_examples(base: str, table: str, body: SqlExamplesIn) -> dict[str, object]:
        return SqlCatalog(service.store).save_examples(
            base,
            table,
            [item.model_dump() for item in body.examples],
        )

    @app.post("/sql-bases/{base}/tables/{table}/examples/generate")
    def generate_sql_example(base: str, table: str, body: SqlExampleQuestion) -> dict[str, str]:
        draft = None
        if "examples" in body.model_fields_set:
            draft = [
                SqlExample(question=item.question.strip(), sql=item.sql.strip())
                for item in body.examples
                if item.question.strip() and item.sql.strip()
            ]
        sql = SqlCatalog(service.store).generate_example(
            service.gateway,
            base,
            table,
            body.question,
            draft,
        )
        return {"sql": sql}

    @app.get("/sql-bases/{base}/preview")
    def preview_sql_base(base: str) -> list[dict[str, object]]:
        return SqlCatalog(service.store).preview(base)

    @app.post("/sql-bases/{base}/query")
    def query_sql_base(base: str, body: SqlQuery) -> list[dict[str, object]]:
        return SqlCatalog(service.store).query(base, body.sql)

    @app.delete("/sql-bases/{base}/tables/{table}")
    def delete_sql_table(base: str, table: str) -> dict[str, str]:
        SqlCatalog(service.store).delete_table(base, table)
        return {"status": "deleted"}

    @app.delete("/sql-bases/{base}")
    def delete_sql_base(base: str) -> dict[str, str]:
        SqlCatalog(service.store).delete_base(base)
        return {"status": "deleted"}

    @app.get("/collections/{name}/documents")
    def list_documents(name: str) -> list[str]:
        return service.list_documents(name)

    @app.delete("/collections/{name}/documents/{document_name}")
    def delete_document(name: str, document_name: str) -> dict[str, str]:
        service.delete_document(name, document_name)
        return {"status": "deleted"}

    @app.get("/embedding-dimension")
    def embedding_dimension() -> dict[str, int]:
        return {"dimension": service.gateway.embedding_dimension()}

    @app.post("/collections/{name}/documents")
    async def upload_document(
        name: str,
        request: Request,
        file: Annotated[UploadFile, File()],
    ) -> UploadOutcome:
        data = await file.read()
        return service.upload(
            name,
            file.filename or "",
            data,
            request.headers.get("content-length"),
        )

    @app.post("/collections/{name}/search")
    def search(name: str, body: SearchRequest) -> list[DocumentHit]:
        return service.search(name, body.query, body.limit)

    return app


def _examples(items: list[ToolExampleIn] | None) -> list[ToolExample] | None:
    if items is None:
        return None
    return [ToolExample(question=item.question, arguments=dict(item.arguments)) for item in items]


def _fields(items: list[StateFieldIn] | None) -> list[StateField] | None:
    if items is None:
        return None
    return [StateField.model_validate(item.model_dump()) for item in items]


def _preview_description(service: CollectionService, body: ToolPreviewIn) -> str:
    about = ""
    if body.kind == "knowledge_search" and body.collection:
        for item in service.list_collections():
            if item.name == body.collection:
                about = item.description
                break
    columns: list = []
    if body.kind == "text2sql" and body.sql_base and body.table:
        try:
            columns = SqlCatalog(service.store).columns(body.sql_base, body.table)
        except CollectionError:
            columns = []
    field_models: list[StateField] = []
    if body.kind == "create_request" and body.fields:
        try:
            field_models = normalize_fields(_fields(body.fields) or [])
        except CollectionError:
            field_models = []
    examples: list[ToolExample] = []
    if body.examples:
        try:
            examples = clean_tool_examples(body.kind, _examples(body.examples))
        except CollectionError:
            examples = []
    try:
        return default_description(
            body.kind,
            collection=body.collection or "",
            about=about,
            table=body.table or "",
            columns=columns,
            examples=examples,
            fields=field_models,
            top_k=body.top_k,
        )
    except CollectionError:
        return default_description(
            body.kind,
            collection=body.collection or "",
            about=about,
            table=body.table or "",
            columns=columns,
            examples=examples,
            fields=field_models,
        )


def _agent_id(request: Request) -> str | None:
    raw = request.headers.get("x-agent-id")
    if raw is None:
        return None
    text = raw.strip()
    return text or None


def _error(detail: str) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": detail})


configure_logging()


def create_production_app() -> FastAPI:
    from agent_api.runtime import build_service

    return create_app(build_service())
