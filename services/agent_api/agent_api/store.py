"""JSON конфигурации агента. Запись через временный файл."""

import re
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field

from agent_api.errors import CollectionError, PromptError
from agent_api.prompt import BUILTIN_IVR_PROMPT, BUILTIN_PROMPT
from agent_api.state import StateField, normalize_fields

TOOL_KINDS = frozenset(
    {"end_dialog", "call_operator", "knowledge_search", "text2sql", "create_request"}
)
PARAMETERLESS_KINDS = frozenset({"end_dialog", "call_operator", "create_request"})
COLUMN_TYPES = frozenset({"TEXT", "INTEGER", "REAL", "BOOLEAN", "DATE"})
_MAX_TOOL_DESCRIPTION = 8000
_MAX_TOOL_EXAMPLES = 20
_MAX_TOOL_QUESTION = 500
_MAX_TOOL_ARGUMENT = 2000
_DEFAULT_TOP_K = 5
_MAX_TOP_K = 50
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class CollectionRecord(BaseModel):
    max_tokens: int = 512
    overlap: int = 64
    distance: str = "cosine"
    hnsw_m: int = 16
    hnsw_ef_construct: int = 100
    description: str = ""


class SqlColumn(BaseModel):
    name: str
    type: str = "TEXT"
    description: str = ""


class SqlExample(BaseModel):
    question: str
    sql: str


class SqlTable(BaseModel):
    name: str
    columns: list[SqlColumn] = Field(default_factory=list)
    examples: list[SqlExample] = Field(default_factory=list)


class SqlBase(BaseModel):
    name: str
    tables: list[SqlTable] = Field(default_factory=list)


class ToolExample(BaseModel):
    question: str = Field(description="Реплика гостя, на которой показан этот вызов.")
    arguments: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Аргументы примера. У поиска ключ user_query, у SQL — sql, "
            "у заявки — ключи её полей. У завершения и оператора аргументов нет."
        ),
    )


class ToolRecord(BaseModel):
    id: str = Field(description="Идентификатор инструмента внутри агента.")
    kind: str = Field(
        description=(
            "Вид: end_dialog, call_operator, knowledge_search, text2sql или create_request."
        )
    )
    collection: str | None = Field(
        default=None,
        description="Коллекция базы знаний. Заполнена у knowledge_search.",
    )
    sql_base: str | None = Field(default=None, description="Имя SQL-базы. Заполнено у text2sql.")
    table: str | None = Field(default=None, description="Имя таблицы внутри SQL-базы.")
    name: str = Field(
        default="",
        description=(
            "Имя функции, которое видит модель. Пустое имя заменяется на вид и короткий id: "
            "search_knowledge_…, query_table_…, create_request_…, end_dialog, call_operator."
        ),
    )
    description: str = Field(
        default="",
        description=(
            "Текст, который модель читает перед вызовом. Пустая строка — встроенныйтекст вида."
        ),
    )
    top_k: int | None = Field(
        default=None,
        description="Сколько документов вернуть поиску. Пусто — 5, допустимо 1–50.",
    )
    examples: list[ToolExample] = Field(
        default_factory=list,
        description="Примеры вызова, они дописываются в описание инструмента.",
    )
    fields: list[StateField] = Field(
        default_factory=list,
        description="Поля заявки у create_request. Пустой список берёт поля состояния агента.",
    )


class RequestRecord(BaseModel):
    id: str = Field(description="Идентификатор сохранённой заявки.")
    agent_id: str | None = Field(default=None, description="Агент, который оформил заявку.")
    values: dict[str, str | int] = Field(
        default_factory=dict,
        description="Собранные поля. Ключи совпадают с key полей заявки.",
    )


class ReasoningOptions(BaseModel):
    mode: str = Field(
        default="",
        description="Пусто, DISABLED или ENABLED_HIDDEN. Так Yandex включает скрытые рассуждения.",
    )


class GenerationSettings(BaseModel):
    temperature: float = Field(
        default=0, description=("Температура генерации от 0 до 1. На замере стоит 0.")
    )
    max_tokens: int = Field(
        default=2000, description=("Предел длины ответа модели, целое не меньше 1.")
    )
    reasoning_options: ReasoningOptions = Field(
        default_factory=ReasoningOptions,
        description="Режим рассуждений модели.",
    )


class AgentRecord(BaseModel):
    id: str
    name: str
    rag_collection: str | None = None
    tools: list[ToolRecord] = Field(default_factory=list)
    system_prompt: str | None = None
    ivr_prompt: str | None = None
    state_fields: list[StateField] = Field(default_factory=list)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)


class AgentSettings(BaseModel):
    rag_collection: str | None = None
    collections: dict[str, CollectionRecord] = Field(default_factory=dict)
    tools: list[ToolRecord] = Field(default_factory=list)
    system_prompt: str | None = None
    ivr_prompt: str | None = None
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    agents: list[AgentRecord] = Field(default_factory=list)
    sql_bases: list[SqlBase] = Field(default_factory=list)
    state_fields: list[StateField] = Field(default_factory=list)
    requests: list[RequestRecord] = Field(default_factory=list)


class SettingsStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._settings = self._read()

    @property
    def rag_collection(self) -> str | None:
        return self._settings.rag_collection

    def get_collection(self, name: str) -> CollectionRecord | None:
        return self._settings.collections.get(name)

    def set_chunking(self, name: str, max_tokens: int, overlap: int) -> None:
        record = self._settings.collections.setdefault(name, CollectionRecord())
        record.max_tokens = max_tokens
        record.overlap = overlap
        self._write()

    def set_description(self, name: str, description: str) -> None:
        text = description.strip()
        if not text:
            raise CollectionError("Опишите, какие документы лежат в коллекции.")
        record = self._settings.collections.setdefault(name, CollectionRecord())
        record.description = text
        self._write()

    def set_index(
        self,
        name: str,
        distance: str,
        hnsw_m: int,
        hnsw_ef_construct: int,
    ) -> None:
        record = self._settings.collections.setdefault(name, CollectionRecord())
        record.distance = distance
        record.hnsw_m = hnsw_m
        record.hnsw_ef_construct = hnsw_ef_construct
        self._write()

    def drop_collection(self, name: str) -> None:
        self._settings.collections.pop(name, None)
        self._forget_collection(self._settings, name)
        for agent in self._settings.agents:
            self._forget_collection(agent, name)
        self._write()

    def list_agents(self) -> list[AgentRecord]:
        self._adopt_legacy()
        return list(self._settings.agents)

    def create_agent(self, name: str) -> AgentRecord:
        self._adopt_legacy()
        text = self._agent_name(name)
        if any(agent.name == text for agent in self._settings.agents):
            raise CollectionError("Агент с таким именем уже есть.")
        record = AgentRecord(id=uuid4().hex, name=text)
        self._settings.agents.append(record)
        self._write()
        return record

    def rename_agent(self, agent_id: str, name: str) -> AgentRecord:
        self._adopt_legacy()
        text = self._agent_name(name)
        target = next((agent for agent in self._settings.agents if agent.id == agent_id), None)
        if target is None:
            raise CollectionError("Агент не найден.")
        if any(agent.id != agent_id and agent.name == text for agent in self._settings.agents):
            raise CollectionError("Агент с таким именем уже есть.")
        target.name = text
        self._write()
        return target

    def _agent_name(self, name: str) -> str:
        text = name.strip()
        if not text:
            raise CollectionError("Укажите имя агента.")
        if len(text) > 80:
            raise CollectionError("Имя агента слишком длинное.")
        return text

    def delete_agent(self, agent_id: str) -> None:
        kept = [agent for agent in self._settings.agents if agent.id != agent_id]
        if len(kept) == len(self._settings.agents):
            raise CollectionError("Агент не найден.")
        self._settings.agents = kept
        self._settings.requests = [
            item for item in self._settings.requests if item.agent_id != agent_id
        ]
        self._write()

    def rag_of(self, agent_id: str | None = None) -> str | None:
        return self._scope(agent_id).rag_collection

    def set_rag(self, name: str | None, agent_id: str | None = None) -> None:
        self._scope(agent_id).rag_collection = name
        self._write()

    def prompt(self, agent_id: str | None = None, channel: str = "chat") -> str:
        scope = self._scope(agent_id)
        if channel == "ivr":
            return BUILTIN_IVR_PROMPT if scope.ivr_prompt is None else scope.ivr_prompt
        return BUILTIN_PROMPT if scope.system_prompt is None else scope.system_prompt

    def prompts(self, agent_id: str | None = None) -> dict[str, str]:
        chat = self.prompt(agent_id, "chat")
        ivr = self.prompt(agent_id, "ivr")
        return {"chat": chat, "ivr": ivr, "prompt": chat}

    def confirm_prompts(self, chat: str, ivr: str, agent_id: str | None = None) -> dict[str, str]:
        chat_text = chat.strip()
        ivr_text = ivr.strip()
        if not chat_text or not ivr_text:
            raise PromptError("Системный промпт пустой.")
        scope = self._scope(agent_id)
        scope.system_prompt = chat_text
        scope.ivr_prompt = ivr_text
        self._write()
        return self.prompts(agent_id)

    def confirm_prompt(self, prompt: str, agent_id: str | None = None) -> str:
        text = prompt.strip()
        if not text:
            raise PromptError("Системный промпт пустой.")
        self._scope(agent_id).system_prompt = text
        self._write()
        return text

    def generation_of(self, agent_id: str | None = None) -> GenerationSettings:
        return self._scope(agent_id).generation.model_copy()

    def save_generation(
        self, settings: GenerationSettings, agent_id: str | None = None
    ) -> GenerationSettings:
        cleaned = clean_generation(settings)
        self._scope(agent_id).generation = cleaned
        self._write()
        return cleaned

    def list_tools(self, agent_id: str | None = None) -> list[ToolRecord]:
        return list(self._scope(agent_id).tools)

    def list_state(self, agent_id: str | None = None) -> list[StateField]:
        return list(self._scope(agent_id).state_fields)

    def save_state(self, fields: list[StateField], agent_id: str | None = None) -> list[StateField]:
        saved = normalize_fields(fields)
        scope = self._scope(agent_id)
        scope.state_fields = saved
        for tool in scope.tools:
            if tool.kind == "create_request":
                tool.fields = list(saved)
        self._write()
        return saved

    def list_requests(self, agent_id: str | None = None) -> list[RequestRecord]:
        return [item for item in self._settings.requests if item.agent_id == agent_id]

    def add_request(self, agent_id: str | None, values: dict[str, str | int]) -> RequestRecord:
        record = RequestRecord(id=uuid4().hex, agent_id=agent_id, values=dict(values))
        self._settings.requests.append(record)
        self._write()
        return record

    def list_sql_bases(self) -> list[SqlBase]:
        return list(self._settings.sql_bases)

    def sql_base(self, name: str) -> SqlBase | None:
        for base in self._settings.sql_bases:
            if base.name == name:
                return base
        return None

    def add_sql_base(self, base: SqlBase) -> SqlBase:
        if self.sql_base(base.name) is not None:
            raise CollectionError("База с таким именем уже есть.")
        self._settings.sql_bases.append(base)
        self._write()
        return base

    def update_sql_column(
        self,
        base_name: str,
        table_name: str,
        column_name: str,
        type_name: str,
        description: str,
    ) -> SqlColumn:
        if type_name not in COLUMN_TYPES:
            raise CollectionError("Неизвестный тип столбца.")
        text = description.strip()
        if not text:
            raise CollectionError("Опишите столбец.")
        column = self._sql_column(base_name, table_name, column_name)
        column.type = type_name
        column.description = text
        self._write()
        return column

    def replace_sql_examples(
        self,
        base_name: str,
        table_name: str,
        examples: list[SqlExample],
    ) -> None:
        base = self.sql_base(base_name)
        if base is None:
            raise CollectionError("База не найдена.")
        table = next((item for item in base.tables if item.name == table_name), None)
        if table is None:
            raise CollectionError("Таблица не найдена.")
        table.examples = list(examples)
        self._write()

    def remove_sql_table(self, base_name: str, table_name: str) -> None:
        base = self.sql_base(base_name)
        if base is None:
            raise CollectionError("База не найдена.")
        kept = [table for table in base.tables if table.name != table_name]
        if len(kept) == len(base.tables):
            raise CollectionError("Таблица не найдена.")
        base.tables = kept
        self._drop_sql_tools(base_name, table_name)
        self._write()

    def remove_sql_base(self, base_name: str) -> None:
        kept = [base for base in self._settings.sql_bases if base.name != base_name]
        if len(kept) == len(self._settings.sql_bases):
            raise CollectionError("База не найдена.")
        self._settings.sql_bases = kept
        self._drop_sql_tools(base_name, None)
        self._write()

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
        scope = self._scope(agent_id)
        if kind not in TOOL_KINDS:
            raise CollectionError("Неизвестный вид инструмента.")
        text = _tool_description(description)
        saved_examples = clean_tool_examples(kind, examples)
        if kind == "text2sql":
            record = self._text2sql_record(scope, collection, sql_base, table)
            record.description = text
            record.examples = saved_examples
        elif kind in PARAMETERLESS_KINDS:
            if any(tool.kind == kind for tool in scope.tools):
                raise CollectionError("Такой инструмент уже добавлен.")
            record = ToolRecord(
                id=uuid4().hex,
                kind=kind,
                description=text,
                examples=saved_examples,
            )
            if kind == "create_request":
                chosen = list(scope.state_fields) if fields is None else normalize_fields(fields)
                record.fields = chosen
                scope.state_fields = list(chosen)
        else:
            if not collection:
                raise CollectionError("Нужно имя коллекции.")
            if any(
                tool.kind == "knowledge_search" and tool.collection == collection
                for tool in scope.tools
            ):
                raise CollectionError("Поиск по этой коллекции уже добавлен.")
            record = ToolRecord(
                id=uuid4().hex,
                kind=kind,
                collection=collection,
                description=text,
                top_k=resolved_top_k(top_k),
                examples=saved_examples,
            )
        record.name = clean_tool_name(function_name)
        _ensure_unique_name(scope.tools, record)
        scope.tools.append(record)
        self._write()
        return record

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
        scope = self._scope(agent_id)
        tool = next((item for item in scope.tools if item.id == tool_id), None)
        if tool is None:
            raise CollectionError("Инструмент не найден.")
        tool.description = _tool_description(description)
        if tool.kind == "knowledge_search":
            if collection and collection != tool.collection:
                if any(
                    item.kind == "knowledge_search" and item.collection == collection
                    for item in scope.tools
                ):
                    raise CollectionError("Поиск по этой коллекции уже добавлен.")
                tool.collection = collection
            tool.top_k = resolved_top_k(tool.top_k if top_k is None else top_k)
        elif tool.kind == "text2sql":
            if sql_base or table:
                self._assign_table(scope, tool, sql_base, table)
        elif tool.kind == "create_request" and fields is not None:
            chosen = normalize_fields(fields)
            tool.fields = chosen
            scope.state_fields = list(chosen)
        if examples is not None:
            tool.examples = clean_tool_examples(tool.kind, examples)
        if function_name is not None:
            tool.name = clean_tool_name(function_name)
            _ensure_unique_name(scope.tools, tool)
        self._write()
        return tool

    def remove_tool(self, tool_id: str, agent_id: str | None = None) -> None:
        scope = self._scope(agent_id)
        kept = [tool for tool in scope.tools if tool.id != tool_id]
        if len(kept) == len(scope.tools):
            raise CollectionError("Инструмент не найден.")
        scope.tools = kept
        self._write()

    def _sql_column(self, base_name: str, table_name: str, column_name: str) -> SqlColumn:
        base = self.sql_base(base_name)
        if base is None:
            raise CollectionError("База не найдена.")
        table = next((item for item in base.tables if item.name == table_name), None)
        if table is None:
            raise CollectionError("Таблица не найдена.")
        column = next((item for item in table.columns if item.name == column_name), None)
        if column is None:
            raise CollectionError("Столбец не найден.")
        return column

    def _text2sql_record(
        self,
        scope: AgentSettings | AgentRecord,
        collection: str | None,
        sql_base: str | None,
        table_name: str | None,
    ) -> ToolRecord:
        if collection and not sql_base:
            raise CollectionError("Коллекция RAG не является таблицей.")
        if not sql_base or not table_name:
            raise CollectionError("Нужна база и таблица.")
        base = self.sql_base(sql_base)
        if base is None:
            if sql_base in self._settings.collections:
                raise CollectionError("Коллекция RAG не является таблицей.")
            raise CollectionError("База не найдена.")
        table = next((item for item in base.tables if item.name == table_name), None)
        if table is None:
            raise CollectionError("Таблица не найдена.")
        if not table.columns or any(not column.description.strip() for column in table.columns):
            raise CollectionError("Таблица не размечена.")
        if any(
            tool.kind == "text2sql" and tool.sql_base == sql_base and tool.table == table_name
            for tool in scope.tools
        ):
            raise CollectionError("Такой запрос к таблице уже добавлен.")
        return ToolRecord(id=uuid4().hex, kind="text2sql", sql_base=sql_base, table=table_name)

    def _assign_table(
        self,
        scope: AgentSettings | AgentRecord,
        tool: ToolRecord,
        sql_base: str | None,
        table_name: str | None,
    ) -> None:
        if tool.sql_base == sql_base and tool.table == table_name:
            return
        replacement = self._text2sql_record(scope, None, sql_base, table_name)
        if any(
            item.id != tool.id
            and item.kind == "text2sql"
            and item.sql_base == sql_base
            and item.table == table_name
            for item in scope.tools
        ):
            raise CollectionError("Такой запрос к таблице уже добавлен.")
        tool.sql_base = replacement.sql_base
        tool.table = replacement.table

    def _drop_sql_tools(self, base_name: str, table_name: str | None) -> None:
        def keep(tool: ToolRecord) -> bool:
            if tool.kind != "text2sql" or tool.sql_base != base_name:
                return True
            if table_name is None:
                return False
            return tool.table != table_name

        self._settings.tools = [tool for tool in self._settings.tools if keep(tool)]
        for agent in self._settings.agents:
            agent.tools = [tool for tool in agent.tools if keep(tool)]

    def _scope(self, agent_id: str | None) -> AgentSettings | AgentRecord:
        if agent_id is None:
            return self._settings
        for agent in self._settings.agents:
            if agent.id == agent_id:
                return agent
        raise CollectionError("Агент не найден.")

    def _adopt_legacy(self) -> None:
        if self._settings.agents:
            return
        legacy = self._settings
        if (
            legacy.system_prompt is None
            and legacy.ivr_prompt is None
            and not legacy.tools
            and legacy.rag_collection is None
            and not legacy.state_fields
        ):
            return
        self._settings.agents.append(
            AgentRecord(
                id=uuid4().hex,
                name="Агент",
                rag_collection=legacy.rag_collection,
                tools=list(legacy.tools),
                system_prompt=legacy.system_prompt,
                ivr_prompt=legacy.ivr_prompt,
                state_fields=list(legacy.state_fields),
                generation=legacy.generation.model_copy(),
            )
        )
        legacy.rag_collection = None
        legacy.tools = []
        legacy.system_prompt = None
        legacy.ivr_prompt = None
        legacy.state_fields = []
        legacy.generation = GenerationSettings()
        self._write()

    def _forget_collection(self, scope: AgentSettings | AgentRecord, name: str) -> None:
        if scope.rag_collection == name:
            scope.rag_collection = None
        scope.tools = [
            tool
            for tool in scope.tools
            if not (tool.kind == "knowledge_search" and tool.collection == name)
        ]

    def _read(self) -> AgentSettings:
        if not self.path.exists():
            return AgentSettings()
        return AgentSettings.model_validate_json(self.path.read_text(encoding="utf-8"))

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(self._settings.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(self.path)


def default_tool_name(kind: str, tool_id: str) -> str:
    if kind == "end_dialog":
        return "end_dialog"
    if kind == "call_operator":
        return "call_operator"
    prefix = {
        "knowledge_search": "search_knowledge",
        "text2sql": "query_table",
        "create_request": "create_request",
    }.get(kind, kind)
    return f"{prefix}_{tool_id[:8]}"


def effective_tool_name(kind: str, tool_id: str, name: str) -> str:
    text = name.strip()
    return text or default_tool_name(kind, tool_id)


def clean_tool_name(value: str) -> str:
    text = value.strip()
    if not text:
        return ""
    if _TOOL_NAME.fullmatch(text) is None:
        raise CollectionError("Имя для модели: латиница, цифры, _ и -, до 64 символов.")
    return text


def _ensure_unique_name(tools: list[ToolRecord], record: ToolRecord) -> None:
    wanted = effective_tool_name(record.kind, record.id, record.name)
    for item in tools:
        if item.id == record.id:
            continue
        if effective_tool_name(item.kind, item.id, item.name) == wanted:
            raise CollectionError("Такое имя для модели уже есть.")


REASONING_MODES = frozenset({"", "DISABLED", "ENABLED_HIDDEN"})


def clean_generation(raw: GenerationSettings) -> GenerationSettings:
    temperature = _bounded_number(raw.temperature, 0, 1, "Температура должна быть от 0 до 1.")
    mode = raw.reasoning_options.mode.strip()
    if mode not in REASONING_MODES:
        raise CollectionError("reasoning_options.mode: DISABLED или ENABLED_HIDDEN.")
    return GenerationSettings(
        temperature=temperature,
        max_tokens=_whole_number(
            raw.max_tokens, 1, None, "max_tokens должен быть целым не меньше 1."
        ),
        reasoning_options=ReasoningOptions(mode=mode),
    )


def _bounded_number(value: object, low: float, high: float, message: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CollectionError(message)
    number = float(value)
    if number > high or number < low:
        raise CollectionError(message)
    return number


def _whole_number(value: object, low: int, high: int | None, message: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CollectionError(message)
    if value < low or (high is not None and value > high):
        raise CollectionError(message)
    return value


def resolved_top_k(value: int | None) -> int:
    if value is None:
        return _DEFAULT_TOP_K
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= _MAX_TOP_K:
        raise CollectionError("Предел поиска должен быть от 1 до 50.")
    return value


def _tool_description(value: str) -> str:
    text = value.strip()
    if len(text) > _MAX_TOOL_DESCRIPTION:
        raise CollectionError("Описание инструмента слишком длинное.")
    return text


def clean_tool_examples(kind: str, raw: list[ToolExample] | None) -> list[ToolExample]:
    if not raw:
        return []
    if kind not in TOOL_KINDS:
        raise CollectionError("Неизвестный вид инструмента.")
    if len(raw) > _MAX_TOOL_EXAMPLES:
        raise CollectionError("Слишком много примеров.")
    cleaned: list[ToolExample] = []
    for item in raw:
        question = item.question.strip()
        if kind in {"text2sql", "knowledge_search"}:
            key = "sql" if kind == "text2sql" else "user_query"
            if not question and not str(item.arguments.get(key, "")).strip():
                continue
        arguments = _example_arguments(kind, item.arguments)
        if not question and not arguments:
            continue
        if not question:
            raise CollectionError("Напишите вопрос.")
        if len(question) > _MAX_TOOL_QUESTION:
            raise CollectionError("Вопрос слишком длинный.")
        cleaned.append(ToolExample(question=question, arguments=arguments))
    return cleaned


def _example_arguments(kind: str, raw: dict[str, str]) -> dict[str, str]:
    if kind in {"end_dialog", "call_operator"}:
        return {}
    if kind == "text2sql":
        return {"sql": _example_value(raw.get("sql", ""))}
    if kind == "knowledge_search":
        return {"user_query": _example_value(raw.get("user_query", ""))}
    saved: dict[str, str] = {}
    for name, value in raw.items():
        key = name.strip()
        text = str(value).strip()
        if not key or not text:
            continue
        if len(key) > 64 or len(text) > _MAX_TOOL_ARGUMENT:
            raise CollectionError("Параметр слишком длинный.")
        saved[key] = text
    return saved


def _example_value(value: object) -> str:
    text = str(value).strip()
    if not text:
        raise CollectionError("Заполните параметры вызова.")
    if len(text) > _MAX_TOOL_ARGUMENT:
        raise CollectionError("Параметр слишком длинный.")
    return text
