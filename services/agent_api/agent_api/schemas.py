"""Схемы HTTP: то, что Swagger показывает у запросов и ответов."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agent_api.state import StateField
from agent_api.store import RequestRecord


class ErrorDetail(BaseModel):
    detail: str = Field(
        description=("Почему запрос отклонён. Текст по-русски, его можно показать человеку.")
    )


class StatusOk(BaseModel):
    status: str = Field(description="ok у проверки живости, deleted после удаления.")


class CreateCollection(BaseModel):
    name: str = Field(
        description="Имя коллекции: латиница, цифры, _ и -, от 1 до 255 символов.",
        examples=["hotel_rooms"],
    )
    distance: str | None = Field(
        default=None,
        description="Метрика близости: cosine, euclid или dot. Пусто — cosine.",
    )
    hnsw_m: int | None = Field(
        default=None,
        description="Число связей узла индекса HNSW. Пусто — 16.",
    )
    hnsw_ef_construct: int | None = Field(
        default=None,
        description="Ширина поиска при построении HNSW. Пусто — 100.",
    )
    max_tokens: int | None = Field(
        default=None,
        description="Длина чанка в токенах токенизатора GigaChat. Пусто — 512.",
    )
    overlap: int | None = Field(
        default=None,
        description="Перекрытие соседних чанков в токенах. Пусто — 64, меньше длины чанка.",
    )


class ChunkingUpdate(BaseModel):
    max_tokens: int = Field(
        description=("Новая длина чанка. Следующая загрузка режет документы заново.")
    )
    overlap: int = Field(description="Новое перекрытие чанков. Должно быть меньше max_tokens.")


class DescriptionUpdate(BaseModel):
    description: str = Field(
        description="О чём документы коллекции. Этот текст попадает в описание инструмента поиска."
    )


class SelectCollection(BaseModel):
    name: str = Field(
        description=("Коллекция, которую агент считает своей базой знаний по умолчанию.")
    )


class SearchRequest(BaseModel):
    query: str = Field(
        description=("Текст, по которому ищутся ближайшие документы."),
        examples=["номер с завтраком"],
    )
    limit: int | None = Field(
        default=None,
        description="Сколько документов вернуть. Пусто — 5, максимум 50.",
    )


class SelectedCollection(BaseModel):
    name: str | None = Field(description="Выбранная коллекция агента. null — ничего не выбрано.")


class CollectionView(BaseModel):
    name: str = Field(description="Имя коллекции в Qdrant.")
    vector_size: int = Field(description="Размерность эмбеддинга, её отдаёт шлюз Yandex.")
    distance: str = Field(description="cosine, euclid или dot.")
    hnsw_m: int = Field(description="Параметр HNSW m.")
    hnsw_ef_construct: int = Field(description="Параметр HNSW ef_construct.")
    max_tokens: int = Field(description="Длина чанка в токенах.")
    overlap: int = Field(description="Перекрытие чанков в токенах.")
    points_count: int = Field(description="Сколько чанков сейчас лежит в коллекции.")
    description: str = Field(
        description=("Описание содержания. Пустая строка, пока его не сохранили.")
    )


class DocumentHit(BaseModel):
    document_name: str = Field(description="Имя документа, из которого взят фрагмент.")
    text: str = Field(description="Полный текст документа, а не отдельный чанк.")


class UploadOutcome(BaseModel):
    documents: list[str] = Field(description="Имена документов, которые попали в коллекцию.")
    chunks: int = Field(description="Сколько чанков записано в Qdrant.")


class StateFieldIn(BaseModel):
    key: str = Field(
        default="",
        description=("Латинский ключ: буква или _, дальше буквы, цифры и _, до 41 символа."),
    )
    label: str = Field(default="", description="Подпись поля.")
    type: str = Field(default="", description="string, date, time, phone, integer или enum.")
    required: bool = Field(
        default=False, description=("Обязательное поле нельзя выдумать и нельзя пропустить.")
    )
    description: str = Field(default="", description="Подсказка модели. До 300 символов.")
    options: list[str] = Field(
        default_factory=list, description=("Варианты списка. Нужны при type=enum.")
    )


class ToolExampleIn(BaseModel):
    question: str = Field(default="", description="Реплика гостя в примере.")
    arguments: dict[str, str] = Field(
        default_factory=dict,
        description="Аргументы примера: user_query, sql или ключи полей заявки.",
    )


class CreateTool(BaseModel):
    """Инструмент, который модель может вызвать на ходе этого агента.

    Виды: `end_dialog` завершает диалог, `call_operator` отдаёт его человеку,
    `knowledge_search` ищет документы коллекции, `text2sql` читает одну SQL-таблицу,
    `create_request` сохраняет заявку из уже названных полей.
    """

    kind: str = Field(
        description=("end_dialog, call_operator, knowledge_search, text2sql илиcreate_request.")
    )
    collection: str | None = Field(
        default=None,
        description="Имя коллекции. Обязательно для knowledge_search.",
    )
    sql_base: str | None = Field(
        default=None, description=("Имя SQL-базы. Обязательно для text2sql.")
    )
    table: str | None = Field(
        default=None, description=("Таблица этой базы. Обязательно для text2sql.")
    )
    description: str = Field(
        default="",
        description=(
            "Что модель должна понять об инструменте. Пусто — текст по умолчаниюдля этого вида."
        ),
    )
    top_k: int | None = Field(
        default=None, description=("Предел документов поиска, 1–50. Пусто — 5.")
    )
    examples: list[ToolExampleIn] | None = Field(
        default=None,
        description="Примеры вызова. Пусто — без примеров.",
    )
    fields: list[StateFieldIn] | None = Field(
        default=None,
        description="Поля заявки для create_request. Пусто — берутся поля состояния агента.",
    )
    name: str = Field(
        default="",
        description=(
            "Имя функции для модели: латиница, цифры, _ и -, до 64 символов. Пусто— имя по виду."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "kind": "knowledge_search",
                    "collection": "hotel_rooms",
                    "top_k": 4,
                    "description": "Ищет номера и услуги только в каталоге отеля.",
                }
            ]
        }
    )


class UpdateTool(BaseModel):
    description: str = Field(default="", description="Новое описание для модели.")
    top_k: int | None = Field(default=None, description="Новый предел поиска.")
    examples: list[ToolExampleIn] | None = Field(
        default=None, description=("Новый набор примеров, он заменяет старый.")
    )
    fields: list[StateFieldIn] | None = Field(default=None, description="Новые поля заявки.")
    collection: str | None = Field(default=None, description="Другая коллекция поиска.")
    sql_base: str | None = Field(default=None, description="Другая SQL-база.")
    table: str | None = Field(default=None, description="Другая таблица.")
    name: str | None = Field(default=None, description="Новое имя функции. null оставляет прежнее.")


class ToolPreviewIn(BaseModel):
    kind: str = Field(description="Вид инструмента, для которого собирается текст описания.")
    collection: str | None = Field(
        default=None, description=("Коллекция, её описание войдёт в текст поиска.")
    )
    sql_base: str | None = Field(default=None, description="SQL-база для текста запроса к таблице.")
    table: str | None = Field(
        default=None, description=("Таблица, столбцы которой перечисляются в тексте.")
    )
    top_k: int | None = Field(
        default=None, description=("Предел документов, он попадает в текст поиска.")
    )
    examples: list[ToolExampleIn] = Field(
        default_factory=list, description=("Примеры, которые допишутся в конец.")
    )
    fields: list[StateFieldIn] = Field(
        default_factory=list, description=("Поля заявки для текста create_request.")
    )


class ImproveDescription(BaseModel):
    description: str = Field(default="", description="Черновик описания инструмента.")
    conditions: str | None = Field(
        default=None,
        description="Что в черновике поправить. Модель возвращает только новый текст.",
    )


class DescriptionView(BaseModel):
    description: str = Field(description="Готовый текст описания.")


class StateUpdate(BaseModel):
    fields: list[StateFieldIn] = Field(
        default_factory=list,
        description="Полный список полей заявки этого агента. Он заменяет предыдущий.",
    )


class StateView(BaseModel):
    fields: list[StateField] = Field(
        description=("Поля заявки, которые агент обязан собрать из слов гостя.")
    )


class RequestView(BaseModel):
    requests: list[RequestRecord] = Field(description="Заявки, которые этот агент уже сохранил.")


class ColumnAnnotation(BaseModel):
    type: str = Field(description="Тип столбца: TEXT, INTEGER, REAL, BOOLEAN или DATE.")
    description: str = Field(
        description=("Что означает столбец. Без описания всех столбцов таблица не размечена.")
    )


class SqlQuery(BaseModel):
    sql: str = Field(
        description=(
            "Один читающий оператор к одной таблице этой базы. Запись и несколько "
            "операторов запрещены."
        ),
        examples=["SELECT name FROM rooms WHERE free = 1"],
    )


class SqlExampleIn(BaseModel):
    question: str = Field(
        default="", description=("Вопрос человека, на который отвечает пример SQL.")
    )
    sql: str = Field(default="", description="Читающий запрос к этой же таблице.")


class SqlExamplesIn(BaseModel):
    examples: list[SqlExampleIn] = Field(
        default_factory=list,
        description="Полный набор примеров таблицы. Он заменяет предыдущий.",
    )


class SqlExampleQuestion(BaseModel):
    question: str = Field(
        default="", description=("Вопрос, для которого модель должна предложить SQL.")
    )
    examples: list[SqlExampleIn] = Field(
        default_factory=list,
        description=(
            "Черновик примеров. Если поле передано, генерация смотрит на него, а не "
            "на сохранённые примеры."
        ),
    )


class SqlColumnView(BaseModel):
    name: str = Field(description="Имя столбца.")
    type: str = Field(description="TEXT, INTEGER, REAL, BOOLEAN или DATE.")
    description: str = Field(description="Пояснение столбца. Пустое, пока столбец не размечен.")


class SqlExampleView(BaseModel):
    question: str = Field(description="Вопрос примера.")
    sql: str = Field(description="SQL примера.")


class SqlTableView(BaseModel):
    name: str = Field(description="Имя таблицы.")
    marked: bool = Field(
        description=("Таблица размечена: столбцы есть и у каждого написано описание.")
    )
    columns: list[SqlColumnView] = Field(description="Столбцы и их разметка.")
    examples: list[SqlExampleView] = Field(
        description=("Примеры вопросов и SQL. Их видит генерация запроса.")
    )


class SqlBaseView(BaseModel):
    name: str = Field(description="Имя SQL-базы. Её файлы общие для всех агентов.")
    tables: list[SqlTableView] = Field(description="Таблицы базы.")


class SqlPreviewTable(BaseModel):
    name: str = Field(description="Имя таблицы.")
    rows: list[dict[str, Any]] = Field(description="Первые строки. Ключи объекта — имена столбцов.")


class SqlText(BaseModel):
    sql: str = Field(description="Один читающий SQL-запрос.")


class ConfirmPrompt(BaseModel):
    prompt: str = Field(
        default="",
        description="Устаревшее имя текста чата. Берётся, если chat пустой.",
    )
    chat: str = Field(default="", description="Системный промпт канала chat.")
    ivr: str = Field(
        default="",
        description=(
            "Системный промпт канала ivr. Чтобы сохранить его вместе с chat, поленужно передать."
        ),
    )
    conditions: str | None = Field(
        default=None,
        description=(
            "Пожелания к правке. Их читает только улучшение промпта, сохранение ихигнорирует."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "chat": "Ты консультант отеля и отвечаешь только по каталогу номеров.",
                    "ivr": (
                        "Ты консультант отеля по телефону и отвечаешь только по каталогуномеров."
                    ),
                }
            ]
        }
    )


class PromptView(BaseModel):
    chat: str = Field(
        description=("Промпт текстового чата. Пока свой не сохранён, отдаётся встроенный.")
    )
    ivr: str = Field(
        description=("Промпт голосового канала. Пока свой не сохранён, отдаётся встроенный.")
    )
    prompt: str = Field(description="То же, что chat. Поле оставлено для старых клиентов.")


class RunMessage(BaseModel):
    role: str = Field(description="user — реплика гостя, assistant — уже сказанный ответ агента.")
    text: str = Field(default="", description="Текст реплики. Пустой текст отклоняется.")


class RunRequest(BaseModel):
    """Один ход диалога. История приходит целиком: сервер сам не помнит прошлые реплики."""

    messages: list[RunMessage] = Field(
        default_factory=list,
        description="Реплики по порядку. Последняя обязана быть от user.",
    )
    channel: str = Field(
        default="chat",
        description="chat берёт промпт чата, ivr — промпт телефона. Другое значение отклоняется.",
        examples=["chat"],
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "channel": "chat",
                    "messages": [
                        {"role": "user", "text": "Есть тихий номер на двоих на следующие выходные?"}
                    ],
                }
            ]
        }
    )


class RunCall(BaseModel):
    name: str = Field(description="Имя функции, которую модель вызвала на этом ходе.")
    arguments: dict[str, Any] = Field(description="Аргументы вызова так, как их вернула модель.")
    result: Any = Field(
        description=(
            "Ответ инструмента, который ушёл обратно модели. "
            "Объект, список или строка. null, если ответа нет."
        )
    )


class RunResult(BaseModel):
    text: str = Field(
        description=("Ответ гостю. Может быть пустым, если ход закончился только флагом.")
    )
    flags: list[str] = Field(
        description=(
            "ended — диалог завершён, operator — нужен человек, "
            "request — заявка сохранена. "
            "ended и operator останавливают цикл. request его не останавливает."
        )
    )
    calls: list[RunCall] = Field(
        description=("Вызовы инструментов по порядку, включая повторные обращения к модели.")
    )


class CreateAgent(BaseModel):
    name: str = Field(
        default="",
        description=(
            "Имя агента для человека. Пробелы по краям снимаются, пустое имя "
            "отклоняется, повтор тоже."
        ),
        examples=["Отель"],
    )


class AgentSummary(BaseModel):
    id: str = Field(
        description=(
            "Идентификатор агента. Его передают заголовком X-Agent-Id во все ручки группы «Агент»."
        ),
        examples=["a1b2c3d4e5f64789ab0123456789abcd"],
    )
    name: str = Field(description="Имя агента.")


class DimensionView(BaseModel):
    dimension: int = Field(
        description=("Размерность эмбеддинга, с которой создаются новые коллекции.")
    )
