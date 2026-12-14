"""Маршруты настройки агента. Браузер ходит только сюда."""

from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from agent_api.access_log import configure_logging, install_access_log
from agent_api.collections import CollectionService
from agent_api.errors import CollectionError, PromptError, RunError
from agent_api.prompt import BUILTIN_IVR_PROMPT, revise_description, revise_prompts, save_prompt
from agent_api.run import run_agent
from agent_api.schemas import (
    AgentSummary,
    ChunkingUpdate,
    CollectionView,
    ColumnAnnotation,
    ConfirmPrompt,
    CreateAgent,
    CreateCollection,
    CreateTool,
    DescriptionUpdate,
    DescriptionView,
    DimensionView,
    DocumentHit,
    ErrorDetail,
    ImproveDescription,
    PromptView,
    RequestView,
    RunRequest,
    RunResult,
    SearchRequest,
    SelectCollection,
    SelectedCollection,
    SqlBaseView,
    SqlExampleQuestion,
    SqlExamplesIn,
    SqlPreviewTable,
    SqlQuery,
    SqlText,
    StateFieldIn,
    StateUpdate,
    StateView,
    StatusOk,
    ToolExampleIn,
    ToolPreviewIn,
    UpdateTool,
    UploadOutcome,
)
from agent_api.sql_tables import SqlCatalog
from agent_api.state import StateField, normalize_fields
from agent_api.store import (
    GenerationSettings,
    SqlExample,
    ToolExample,
    ToolRecord,
    clean_tool_examples,
)
from agent_api.tools import default_description

_SWAGGER_DIR = Path(__file__).resolve().parent / "static" / "swagger"

API_DESCRIPTION = """
Диалоговый консультант: одна надстройка над языковой моделью для разных заказчиков.
Меняются данные агента — каталог, таблицы, поля заявки и промпт, — а не код.

## Какой агент

`GET /agents` возвращает идентификатор. Его передают заголовком **X-Agent-Id**
на ход, промпт, генерацию, инструменты, заявку и выбранную коллекцию.
В Swagger заголовок виден у каждой такой ручки: заполните его и нажмите Execute.

Без заголовка читается устаревший общий конфиг, это не именованный агент.
Неизвестный идентификатор отвечает `400` и текстом «Агент не найден.»
Пустой заголовок равен его отсутствию.

## Что общее

Коллекции Qdrant и SQL-базы общие. У каждого агента свои промпт chat и ivr,
инструменты, параметры генерации, поля заявки, сохранённые заявки и выбранная коллекция.

## Ход

`POST /agent/run` проводит одну реплику. Прошлые реплики присылает клиент:
сервер диалог не запоминает. В ответе текст гостю, вызовы инструментов
с их ответами и флаги `ended`, `operator` или `request`.
`request` значит, что заявка сохранена, и цикл не останавливает.

`channel=chat` берёт промпт чата. `channel=ivr` берёт промпт телефона.
Распознавание и синтез речи в эту итерацию не входят: на вход уже приходит текст.

Деловая ошибка — `400` и `{"detail": "текст по-русски"}`.
Тело не по схеме — `422`. Идея продукта и устройство — в каталоге `docs` репозитория.
""".strip()

TAGS: list[dict[str, str]] = [
    {"name": "Служебное", "description": "Проверка, что процесс API отвечает."},
    {
        "name": "Агенты",
        "description": "Именованные консультанты. Идентификатор из списка кладётся в X-Agent-Id.",
    },
    {
        "name": "Ход",
        "description": "Один шаг диалога выбранного агента: промпт, инструменты и ответ модели.",
    },
    {
        "name": "Промпт",
        "description": "Системные тексты каналов chat и ivr выбранного агента.",
    },
    {
        "name": "Генерация",
        "description": "Температура, предел токенов и режим рассуждений выбранного агента.",
    },
    {
        "name": "Инструменты",
        "description": "Функции, которые модель выбранного агента может вызвать.",
    },
    {
        "name": "Заявка",
        "description": "Поля, которые агент собирает из слов гостя, и уже сохранённые заявки.",
    },
    {
        "name": "Базы знаний",
        "description": "Коллекции документов в Qdrant. Сами коллекции общие, выбор — у агента.",
    },
    {
        "name": "SQL",
        "description": "Таблицы, которые инструмент text2sql читает одним запросом. Базы общие.",
    },
]

CLIENT_ERROR: dict[int | str, dict[str, Any]] = {
    400: {
        "model": ErrorDetail,
        "description": "Правило сервиса нарушено. Причина лежит в detail.",
    }
}

_AGENT_HEADER = (
    "Идентификатор из GET /agents. С ним читаются и меняются промпт, инструменты, "
    "генерация, заявка и ход именно этого агента. Без заголовка — устаревший общий конфиг. "
    "Неизвестный id отклоняется текстом «Агент не найден.»"
)


def current_agent(
    x_agent_id: Annotated[
        str | None,
        Header(
            alias="X-Agent-Id",
            description=_AGENT_HEADER,
            examples=["a1b2c3d4e5f64789ab0123456789abcd"],
        ),
    ] = None,
) -> str | None:
    if x_agent_id is None:
        return None
    text = x_agent_id.strip()
    return text or None


AgentId = Annotated[str | None, Depends(current_agent)]


def create_app(service: CollectionService) -> FastAPI:
    app = FastAPI(
        title="Universal Consultant",
        summary="Консультант по данным заказчика: каталог, таблицы и заявка после слов гостя.",
        description=API_DESCRIPTION,
        version="0.1.0",
        openapi_tags=TAGS,
        docs_url=None,
    )
    install_access_log(app)
    app.state.service = service
    app.mount("/swagger", StaticFiles(directory=_SWAGGER_DIR), name="swagger")

    @app.exception_handler(CollectionError)
    def collection_error(_request: Request, exc: CollectionError):
        return _error(str(exc))

    @app.exception_handler(PromptError)
    def prompt_error(_request: Request, exc: PromptError):
        return _error(str(exc))

    @app.exception_handler(RunError)
    def run_error(_request: Request, exc: RunError):
        return _error(str(exc))

    @app.get("/", include_in_schema=False)
    def open_docs(request: Request) -> RedirectResponse:
        return RedirectResponse(_prefixed(request, "/docs"))

    @app.get("/docs", include_in_schema=False)
    def swagger_ui(request: Request) -> HTMLResponse:
        return get_swagger_ui_html(
            openapi_url=_prefixed(request, app.openapi_url),
            title="Universal Consultant — Swagger",
            swagger_js_url=_prefixed(request, "/swagger/swagger-ui-bundle.js"),
            swagger_css_url=_prefixed(request, "/swagger/swagger-ui.css"),
            swagger_favicon_url=_prefixed(request, "/swagger/favicon.svg"),
            swagger_ui_parameters={
                "deepLinking": True,
                "displayRequestDuration": True,
                "docExpansion": "list",
                "defaultModelsExpandDepth": 2,
                "defaultModelExpandDepth": 2,
                "filter": True,
                "tryItOutEnabled": True,
            },
        )

    @app.get("/health", tags=["Служебное"], summary="Проверка живости", response_model=StatusOk)
    def health() -> StatusOk:
        """Процесс API поднят. Qdrant, шлюз и ключ Yandex здесь не проверяются."""
        return StatusOk(status="ok")

    @app.get(
        "/collections",
        tags=["Базы знаний"],
        summary="Список коллекций",
        response_model=list[CollectionView],
    )
    def list_collections() -> list[CollectionView]:
        """Все коллекции документов. Они общие: любой агент может повесить на них поиск."""
        return service.list_collections()

    @app.post(
        "/collections",
        tags=["Базы знаний"],
        summary="Создать коллекцию",
        response_model=CollectionView,
        responses=CLIENT_ERROR,
    )
    def create_collection(body: CreateCollection) -> CollectionView:
        """Пустая коллекция в Qdrant. Размерность вектора берётся у шлюза эмбеддингов."""
        return service.create(
            body.name,
            distance=body.distance,
            hnsw_m=body.hnsw_m,
            hnsw_ef_construct=body.hnsw_ef_construct,
            max_tokens=body.max_tokens,
            overlap=body.overlap,
        )

    @app.delete(
        "/collections/{name}",
        tags=["Базы знаний"],
        summary="Удалить коллекцию",
        response_model=StatusOk,
        responses=CLIENT_ERROR,
    )
    def delete_collection(name: str) -> StatusOk:
        """Удаляет коллекцию и снимает её с инструментов и выбора у всех агентов."""
        service.delete(name)
        return StatusOk(status="deleted")

    @app.put(
        "/collections/{name}/chunking",
        tags=["Базы знаний"],
        summary="Длина чанка",
        response_model=CollectionView,
        responses=CLIENT_ERROR,
    )
    def update_chunking(name: str, body: ChunkingUpdate) -> CollectionView:
        """Новые длина и перекрытие действуют на следующую загрузку документов."""
        return service.update_chunking(name, body.max_tokens, body.overlap)

    @app.put(
        "/collections/{name}/description",
        tags=["Базы знаний"],
        summary="Описание коллекции",
        response_model=CollectionView,
        responses=CLIENT_ERROR,
    )
    def update_description(name: str, body: DescriptionUpdate) -> CollectionView:
        """Коротко, какие документы лежат внутри. Текст уходит в описание поиска."""
        return service.update_description(name, body.description)

    @app.get(
        "/agents",
        tags=["Агенты"],
        summary="Список агентов",
        response_model=list[AgentSummary],
    )
    def list_agents() -> list[AgentSummary]:
        """Имя и идентификатор каждого консультанта. Идентификатор нужен в X-Agent-Id."""
        return [AgentSummary(id=item.id, name=item.name) for item in service.store.list_agents()]

    @app.post(
        "/agents",
        tags=["Агенты"],
        summary="Создать агента",
        response_model=AgentSummary,
        responses=CLIENT_ERROR,
    )
    def create_agent(body: CreateAgent) -> AgentSummary:
        """Новый консультант со встроенными промптами и без инструментов."""
        agent = service.store.create_agent(body.name)
        return AgentSummary(id=agent.id, name=agent.name)

    @app.put(
        "/agents/{agent_id}",
        tags=["Агенты"],
        summary="Переименовать агента",
        response_model=AgentSummary,
        responses=CLIENT_ERROR,
    )
    def rename_agent(agent_id: str, body: CreateAgent) -> AgentSummary:
        """Меняет только имя. Идентификатор и настройки остаются."""
        agent = service.store.rename_agent(agent_id, body.name)
        return AgentSummary(id=agent.id, name=agent.name)

    @app.delete(
        "/agents/{agent_id}",
        tags=["Агенты"],
        summary="Удалить агента",
        response_model=StatusOk,
        responses=CLIENT_ERROR,
    )
    def delete_agent(agent_id: str) -> StatusOk:
        """Удаляет агента, его инструменты и заявки. Коллекции и SQL-базы не трогает."""
        service.store.delete_agent(agent_id)
        return StatusOk(status="deleted")

    @app.get(
        "/agent/rag-collection",
        tags=["Базы знаний"],
        summary="Выбранная коллекция агента",
        response_model=SelectedCollection,
        responses=CLIENT_ERROR,
    )
    def get_selected(agent_id: AgentId) -> SelectedCollection:
        """Коллекция, которую агент считает своей базой. null — выбор ещё не сделан."""
        return SelectedCollection(name=service.selected(agent_id))

    @app.put(
        "/agent/rag-collection",
        tags=["Базы знаний"],
        summary="Выбрать коллекцию агента",
        response_model=SelectedCollection,
        responses=CLIENT_ERROR,
    )
    def select_collection(body: SelectCollection, agent_id: AgentId) -> SelectedCollection:
        """Запоминает коллекцию за этим агентом. Саму коллекцию не создаёт."""
        service.select(body.name, agent_id)
        return SelectedCollection(name=body.name)

    @app.get(
        "/agent/prompt",
        tags=["Промпт"],
        summary="Промпты агента",
        response_model=PromptView,
        responses=CLIENT_ERROR,
    )
    def get_prompt(agent_id: AgentId) -> PromptView:
        """Тексты chat и ivr. Пока свой текст не сохранён, отдаётся встроенный."""
        return service.store.prompts(agent_id)

    @app.post(
        "/agent/prompt",
        tags=["Промпт"],
        summary="Сохранить промпты",
        response_model=PromptView,
        responses=CLIENT_ERROR,
    )
    def confirm_prompt(body: ConfirmPrompt, agent_id: AgentId) -> PromptView:
        """Записывает промпт чата. Если в теле есть поле ivr, записывает оба канала сразу."""
        chat = body.chat.strip() or body.prompt.strip()
        if "ivr" in body.model_fields_set:
            return service.store.confirm_prompts(chat, body.ivr, agent_id)
        save_prompt(service.store, chat, agent_id)
        return service.store.prompts(agent_id)

    @app.post(
        "/agent/prompt/improve",
        tags=["Промпт"],
        summary="Поправить промпты моделью",
        response_model=PromptView,
        responses=CLIENT_ERROR,
    )
    def improve_prompt(body: ConfirmPrompt) -> PromptView:
        """Просит модель минимально поправить оба текста под conditions. Ничего не сохраняет."""
        chat = body.chat.strip() or body.prompt.strip()
        ivr = body.ivr if "ivr" in body.model_fields_set else BUILTIN_IVR_PROMPT
        revised_chat, revised_ivr = revise_prompts(service.gateway, chat, ivr, body.conditions)
        return PromptView(chat=revised_chat, ivr=revised_ivr, prompt=revised_chat)

    @app.get(
        "/agent/generation",
        tags=["Генерация"],
        summary="Параметры генерации",
        response_model=GenerationSettings,
        responses=CLIENT_ERROR,
    )
    def get_generation(agent_id: AgentId) -> GenerationSettings:
        """Температура, max_tokens и режим рассуждений этого агента."""
        return service.store.generation_of(agent_id)

    @app.put(
        "/agent/generation",
        tags=["Генерация"],
        summary="Сохранить параметры генерации",
        response_model=GenerationSettings,
        responses=CLIENT_ERROR,
    )
    def put_generation(body: GenerationSettings, agent_id: AgentId) -> GenerationSettings:
        """Температура от 0 до 1. mode пустой, DISABLED или ENABLED_HIDDEN."""
        return service.store.save_generation(body, agent_id)

    @app.post(
        "/agent/run",
        tags=["Ход"],
        summary="Провести реплику",
        response_model=RunResult,
        responses=CLIENT_ERROR,
    )
    def run_turn(body: RunRequest, agent_id: AgentId) -> RunResult:
        """Собирает сохранённые промпт и инструменты агента и прогоняет цикл модели.

        История передаётся целиком, последняя реплика — от гостя.
        Модель вызывает инструменты, пока не ответит текстом или не поставит флаг
        завершения либо перевода на оператора. Флаг сохранённой заявки цикл не
        останавливает. Больше восьми обращений к модели ход не живёт.
        В каждом вызове есть ответ инструмента.
        """
        return run_agent(
            service,
            [item.model_dump() for item in body.messages],
            agent_id,
            body.channel,
        )

    @app.get(
        "/agent/state",
        tags=["Заявка"],
        summary="Поля заявки",
        response_model=StateView,
        responses=CLIENT_ERROR,
    )
    def get_state(agent_id: AgentId) -> StateView:
        """Какие поля агент имеет право брать только из слов гостя."""
        return StateView(fields=service.store.list_state(agent_id))

    @app.put(
        "/agent/state",
        tags=["Заявка"],
        summary="Сохранить поля заявки",
        response_model=StateView,
        responses=CLIENT_ERROR,
    )
    def put_state(body: StateUpdate, agent_id: AgentId) -> StateView:
        """Заменяет поля заявки целиком. Ключ латинский, тип из списка string, date, time,
        phone, integer, enum.
        """
        fields = [StateField.model_validate(item.model_dump()) for item in body.fields]
        return StateView(fields=service.store.save_state(fields, agent_id))

    @app.get(
        "/agent/requests",
        tags=["Заявка"],
        summary="Сохранённые заявки",
        response_model=RequestView,
        responses=CLIENT_ERROR,
    )
    def list_requests(agent_id: AgentId) -> RequestView:
        """Заявки, которые инструмент create_request уже записал для этого агента."""
        return RequestView(requests=service.store.list_requests(agent_id))

    @app.get(
        "/agent/tools",
        tags=["Инструменты"],
        summary="Инструменты агента",
        response_model=list[ToolRecord],
        responses=CLIENT_ERROR,
    )
    def list_tools(agent_id: AgentId) -> list[ToolRecord]:
        """Что модель этого агента может вызвать на ходе."""
        return service.list_tools(agent_id)

    @app.post(
        "/agent/tools/preview",
        tags=["Инструменты"],
        summary="Черновик описания",
        response_model=DescriptionView,
        responses=CLIENT_ERROR,
    )
    def preview_tool(body: ToolPreviewIn) -> DescriptionView:
        """Собирает текст описания из вида, коллекции или таблицы и примеров. Не сохраняет."""
        return DescriptionView(description=_preview_description(service, body))

    @app.post(
        "/agent/tools/improve",
        tags=["Инструменты"],
        summary="Поправить описание моделью",
        response_model=DescriptionView,
        responses=CLIENT_ERROR,
    )
    def improve_tool(body: ImproveDescription) -> DescriptionView:
        """Просит модель переписать описание под conditions. Ничего не сохраняет."""
        return DescriptionView(
            description=revise_description(service.gateway, body.description, body.conditions)
        )

    @app.post(
        "/agent/tools",
        tags=["Инструменты"],
        summary="Добавить инструмент",
        response_model=ToolRecord,
        responses=CLIENT_ERROR,
    )
    def create_tool(body: CreateTool, agent_id: AgentId) -> ToolRecord:
        """Вешает функцию на агента из заголовка.

        `knowledge_search` требует существующую коллекцию. `text2sql` — размеченную таблицу.
        `create_request` оформляет заявку из полей. `end_dialog` и `call_operator` аргументов
        не принимают. Повтор того же вида с той же целью у агента отклоняется.
        """
        return service.add_tool(
            body.kind,
            body.collection,
            agent_id,
            sql_base=body.sql_base,
            table=body.table,
            description=body.description,
            top_k=body.top_k,
            examples=_examples(body.examples),
            fields=_fields(body.fields),
            function_name=body.name,
        )

    @app.put(
        "/agent/tools/{tool_id}",
        tags=["Инструменты"],
        summary="Изменить инструмент",
        response_model=ToolRecord,
        responses=CLIENT_ERROR,
    )
    def update_tool(tool_id: str, body: UpdateTool, agent_id: AgentId) -> ToolRecord:
        """Меняет описание, примеры, имя для модели и привязку к коллекции или таблице."""
        return service.update_tool(
            tool_id,
            agent_id,
            description=body.description,
            top_k=body.top_k,
            examples=_examples(body.examples),
            fields=_fields(body.fields),
            collection=body.collection,
            sql_base=body.sql_base,
            table=body.table,
            function_name=body.name,
        )

    @app.delete(
        "/agent/tools/{tool_id}",
        tags=["Инструменты"],
        summary="Удалить инструмент",
        response_model=StatusOk,
        responses=CLIENT_ERROR,
    )
    def delete_tool(tool_id: str, agent_id: AgentId) -> StatusOk:
        """Снимает инструмент только у агента из заголовка."""
        service.remove_tool(tool_id, agent_id)
        return StatusOk(status="deleted")

    @app.get("/sql-bases", tags=["SQL"], summary="Список SQL-баз", response_model=list[SqlBaseView])
    def list_sql_bases() -> list[SqlBaseView]:
        """Базы и таблицы со столбцами, разметкой и примерами. Общие для всех агентов."""
        return SqlCatalog(service.store).list_views()

    @app.post(
        "/sql-bases",
        tags=["SQL"],
        summary="Загрузить SQL-базу",
        response_model=SqlBaseView,
        responses=CLIENT_ERROR,
    )
    async def create_sql_base(
        name: Annotated[str, Form(description="Имя базы: латиница, цифры, _ и -.")],
        files: Annotated[
            list[UploadFile],
            File(description="csv, txt, xlsx, json или один файл sqlite."),
        ],
        separator: Annotated[
            str,
            Form(
                description=("Разделитель csv и txt, один символ. Для остальных форматов не нужен.")
            ),
        ] = "",
    ) -> SqlBaseView:
        """Кладёт таблицы в sqlite. Для csv и txt нужен разделитель.

        Файл sqlite загружается один.
        """
        payloads = [(item.filename or "", await item.read()) for item in files]
        return SqlCatalog(service.store).create(name, payloads, separator or None)

    @app.put(
        "/sql-bases/{base}/tables/{table}/columns/{column}",
        tags=["SQL"],
        summary="Разметить столбец",
        response_model=SqlBaseView,
        responses=CLIENT_ERROR,
    )
    def save_sql_column(
        base: str,
        table: str,
        column: str,
        body: ColumnAnnotation,
    ) -> SqlBaseView:
        """Тип и смысл столбца. Таблица считается размеченной, когда описан каждый столбец."""
        return SqlCatalog(service.store).save_column(
            base, table, column, body.type, body.description
        )

    @app.put(
        "/sql-bases/{base}/tables/{table}/examples",
        tags=["SQL"],
        summary="Примеры SQL",
        response_model=SqlBaseView,
        responses=CLIENT_ERROR,
    )
    def save_sql_examples(base: str, table: str, body: SqlExamplesIn) -> SqlBaseView:
        """Заменяет примеры вопросов и запросов. Каждый запрос проверяется как читающий."""
        return SqlCatalog(service.store).save_examples(
            base,
            table,
            [item.model_dump() for item in body.examples],
        )

    @app.post(
        "/sql-bases/{base}/tables/{table}/examples/generate",
        tags=["SQL"],
        summary="Предложить SQL",
        response_model=SqlText,
        responses=CLIENT_ERROR,
    )
    def generate_sql_example(base: str, table: str, body: SqlExampleQuestion) -> SqlText:
        """Модель пишет один читающий запрос по вопросу. Пример не сохраняется."""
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
        return SqlText(sql=sql)

    @app.get(
        "/sql-bases/{base}/preview",
        tags=["SQL"],
        summary="Первые строки",
        response_model=list[SqlPreviewTable],
        responses=CLIENT_ERROR,
    )
    def preview_sql_base(base: str) -> list[SqlPreviewTable]:
        """Показывает начало каждой таблицы, чтобы сверить загрузку и имена столбцов."""
        return SqlCatalog(service.store).preview(base)

    @app.post(
        "/sql-bases/{base}/query",
        tags=["SQL"],
        summary="Прочитать таблицу",
        responses=CLIENT_ERROR,
    )
    def query_sql_base(base: str, body: SqlQuery) -> list[dict[str, object]]:
        """Один SELECT к одной таблице базы. Запись, чужая таблица и несколько операторов запрещены.

        Ответ — список строк. Ключи объекта совпадают с именами столбцов.
        """
        return SqlCatalog(service.store).query(base, body.sql)

    @app.delete(
        "/sql-bases/{base}/tables/{table}",
        tags=["SQL"],
        summary="Удалить таблицу",
        response_model=StatusOk,
        responses=CLIENT_ERROR,
    )
    def delete_sql_table(base: str, table: str) -> StatusOk:
        """Удаляет таблицу и инструменты text2sql, которые на неё ссылались."""
        SqlCatalog(service.store).delete_table(base, table)
        return StatusOk(status="deleted")

    @app.delete(
        "/sql-bases/{base}",
        tags=["SQL"],
        summary="Удалить SQL-базу",
        response_model=StatusOk,
        responses=CLIENT_ERROR,
    )
    def delete_sql_base(base: str) -> StatusOk:
        """Удаляет базу и все инструменты, которые читали её таблицы."""
        SqlCatalog(service.store).delete_base(base)
        return StatusOk(status="deleted")

    @app.get(
        "/collections/{name}/documents",
        tags=["Базы знаний"],
        summary="Имена документов",
        responses=CLIENT_ERROR,
    )
    def list_documents(name: str) -> list[str]:
        """Имена документов коллекции без текста."""
        return service.list_documents(name)

    @app.delete(
        "/collections/{name}/documents/{document_name}",
        tags=["Базы знаний"],
        summary="Удалить документ",
        response_model=StatusOk,
        responses=CLIENT_ERROR,
    )
    def delete_document(name: str, document_name: str) -> StatusOk:
        """Удаляет документ и его чанки из коллекции."""
        service.delete_document(name, document_name)
        return StatusOk(status="deleted")

    @app.get(
        "/embedding-dimension",
        tags=["Базы знаний"],
        summary="Размерность эмбеддинга",
        response_model=DimensionView,
    )
    def embedding_dimension() -> DimensionView:
        """Сколько чисел в векторе. Новая коллекция создаётся с этой размерностью."""
        return DimensionView(dimension=service.gateway.embedding_dimension())

    @app.post(
        "/collections/{name}/documents",
        tags=["Базы знаний"],
        summary="Загрузить документ",
        response_model=UploadOutcome,
        responses=CLIENT_ERROR,
    )
    async def upload_document(
        name: str,
        request: Request,
        file: Annotated[
            UploadFile,
            File(description="Файл .txt, .md или JSON-карточки с полями name и fulltext."),
        ],
    ) -> UploadOutcome:
        """Режет файл на чанки, считает эмбеддинги и кладёт их в коллекцию.

        JSON — одна карточка или список карточек. У карточки обязательны name и fulltext.
        Повторная загрузка того же имени заменяет документ.
        """
        data = await file.read()
        return service.upload(
            name,
            file.filename or "",
            data,
            request.headers.get("content-length"),
        )

    @app.post(
        "/collections/{name}/search",
        tags=["Базы знаний"],
        summary="Найти документы",
        response_model=list[DocumentHit],
        responses=CLIENT_ERROR,
    )
    def search(name: str, body: SearchRequest) -> list[DocumentHit]:
        """Ближайшие документы по смыслу запроса. В ответе полный текст, не отдельный чанк."""
        return service.search(name, body.query, body.limit)

    return app


def _prefixed(request: Request, path: str) -> str:
    root = request.scope.get("root_path", "").rstrip("/")
    return f"{root}{path}"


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


def _error(detail: str) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": detail})


configure_logging()


def create_production_app() -> FastAPI:
    from agent_api.runtime import build_service

    return create_app(build_service())
