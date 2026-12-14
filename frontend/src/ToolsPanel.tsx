import { useEffect, useState } from "react"

import {
  toolsApi as defaultApi,
  type AgentTool,
  type Collection,
  type SqlTableRef,
  type StateField,
  type StateFieldType,
  type ToolExample,
  type ToolSettings,
  type ToolsApi,
} from "./api"

export type ToolControl = "collection" | "text" | "table"

export type ToolKind = {
  id: string
  label: string
  field?: { label: string; control: ToolControl }
}

type CallParameter = {
  name: string
  type: string
  description: string
}

const FIELD_TYPES: { id: StateFieldType; label: string }[] = [
  { id: "string", label: "строка" },
  { id: "date", label: "дата" },
  { id: "time", label: "время" },
  { id: "phone", label: "телефон" },
  { id: "integer", label: "целое" },
  { id: "enum", label: "список" },
]

const AUTO_NAMES: Record<string, string> = {
  end_dialog: "end_dialog",
  call_operator: "call_operator",
  knowledge_search: "search_knowledge",
  text2sql: "query_table",
  create_request: "create_request",
}

const CALL_PARAMETERS: Record<string, CallParameter[]> = {
  knowledge_search: [
    {
      name: "user_query",
      type: "строка",
      description: "Текст запроса к базе знаний",
    },
  ],
  text2sql: [
    {
      name: "sql",
      type: "строка",
      description: "Один читающий SQL-запрос к этой таблице",
    },
  ],
}

export const toolKinds: ToolKind[] = [
  { id: "end_dialog", label: "Окончание диалога" },
  { id: "call_operator", label: "Вызов оператора" },
  {
    id: "knowledge_search",
    label: "Поиск по базе знаний (RAG)",
    field: { label: "Коллекция", control: "collection" },
  },
  {
    id: "text2sql",
    label: "Поиск по базе данных (Text2SQL)",
    field: { label: "Таблица", control: "table" },
  },
  { id: "create_request", label: "Свой инструмент" },
]

type ToolsPanelProps = {
  api?: ToolsApi
  kinds?: ToolKind[]
}

export function ToolsPanel({ api = defaultApi, kinds = toolKinds }: ToolsPanelProps) {
  const [tools, setTools] = useState<AgentTool[]>([])
  const [collections, setCollections] = useState<Collection[]>([])
  const [tables, setTables] = useState<SqlTableRef[]>([])
  const [open, setOpen] = useState(false)
  const [editingId, setEditingId] = useState<string | null>(null)
  const [kindId, setKindId] = useState("")
  const [collection, setCollection] = useState("")
  const [tableChoice, setTableChoice] = useState("")
  const [topK, setTopK] = useState(5)
  const [examples, setExamples] = useState<ToolExample[]>([])
  const [fields, setFields] = useState<StateField[]>([])
  const [description, setDescription] = useState("")
  const [dirty, setDirty] = useState(false)
  const [toolName, setToolName] = useState("")
  const [nameDirty, setNameDirty] = useState(false)
  const [editingDescription, setEditingDescription] = useState(false)
  const [conditions, setConditions] = useState("")
  const [pending, setPending] = useState(false)
  const [fieldKey, setFieldKey] = useState("")
  const [fieldLabel, setFieldLabel] = useState("")
  const [fieldType, setFieldType] = useState<StateFieldType>("string")
  const [fieldRequired, setFieldRequired] = useState(true)
  const [fieldDescription, setFieldDescription] = useState("")
  const [fieldOptions, setFieldOptions] = useState("")
  const [text, setText] = useState("")
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const selected = kinds.find((item) => item.id === kindId)
  const parameters = callParameters(kindId, fields)
  const table = splitTable(tableChoice)

  useEffect(() => {
    void Promise.all([api.listTools(), api.listCollections(), api.listTables()])
      .then(([nextTools, nextCollections, nextTables]) => {
        setTools(nextTools)
        setCollections(nextCollections)
        setTables(nextTables)
        setCollection(nextCollections[0]?.name ?? "")
        setTableChoice(nextTables[0] ? `${nextTables[0].base}.${nextTables[0].table}` : "")
      })
      .catch((reason: unknown) => setError(message(reason)))
  }, [api])

  useEffect(() => {
    if (!kindId || dirty) {
      return
    }
    let cancelled = false
    void api
      .previewDescription(
        kindId,
        collection || undefined,
        splitTable(tableChoice),
        previewSettings(kindId, topK, examples, fields),
      )
      .then((text) => {
        if (!cancelled) {
          setDescription(text)
        }
      })
      .catch((reason: unknown) => {
        if (!cancelled) {
          setError(message(reason))
        }
      })
    return () => {
      cancelled = true
    }
  }, [api, kindId, collection, tableChoice, topK, examples, fields, dirty])

  function chooseKind(next: string) {
    setKindId(next)
    setEditingId(null)
    setExamples([])
    setFields([])
    setDescription("")
    setDirty(false)
    setToolName(AUTO_NAMES[next] ?? "")
    setNameDirty(false)
    setEditingDescription(false)
    setConditions("")
    setError(null)
    setNotice(null)
  }

  function startAdd() {
    setOpen(true)
    setEditingId(null)
    setKindId("")
    setExamples([])
    setFields([])
    setDescription("")
    setDirty(false)
    setToolName("")
    setNameDirty(false)
    setEditingDescription(false)
    setConditions("")
    setTopK(5)
    setError(null)
    setNotice(null)
  }

  function configure(tool: AgentTool) {
    setOpen(true)
    setEditingId(tool.id)
    setKindId(tool.kind)
    setCollection(tool.collection ?? collections[0]?.name ?? "")
    setTableChoice(
      tool.sql_base && tool.table ? `${tool.sql_base}.${tool.table}` : tableChoice,
    )
    setTopK(tool.top_k ?? 5)
    setExamples((tool.examples ?? []).map((item) => ({ ...item, arguments: { ...item.arguments } })))
    setFields((tool.fields ?? []).map((field) => ({ ...field, options: [...field.options] })))
    setDescription(tool.description ?? "")
    setDirty(Boolean(tool.description?.trim()))
    setToolName(tool.name?.trim() || defaultToolName(tool.kind, tool.id))
    setNameDirty(Boolean(tool.name?.trim()))
    setEditingDescription(false)
    setConditions("")
    setError(null)
    setNotice(null)
  }

  function addExample() {
    const arguments_: Record<string, string> = {}
    for (const parameter of parameters) {
      arguments_[parameter.name] = ""
    }
    setExamples((current) => [...current, { question: "", arguments: arguments_ }])
  }

  function addField() {
    const field: StateField = {
      key: fieldKey.trim(),
      label: fieldLabel.trim(),
      type: fieldType,
      required: fieldRequired,
      description: fieldDescription.trim(),
      options: fieldType === "enum" ? splitOptions(fieldOptions) : [],
    }
    setFields((current) => [...current, field])
    setFieldKey("")
    setFieldLabel("")
    setFieldType("string")
    setFieldRequired(true)
    setFieldDescription("")
    setFieldOptions("")
    setNotice("Поле добавлено.")
  }

  async function generate(index: number) {
    if (!table) {
      return
    }
    const draft = examples[index]
    if (!draft) {
      return
    }
    setError(null)
    setNotice(null)
    try {
      const sql = await api.generateSql(table.base, table.table, draft.question, examples)
      setExamples((current) =>
        current.map((item, itemIndex) =>
          itemIndex === index ? { ...item, arguments: { ...item.arguments, sql } } : item,
        ),
      )
    } catch (reason) {
      setError(message(reason))
    }
  }

  async function improve() {
    if (pending || !conditions.trim()) {
      return
    }
    setPending(true)
    setError(null)
    setNotice(null)
    try {
      setDescription(await api.improveDescription(description, conditions))
      setDirty(true)
    } catch (reason) {
      setError(message(reason))
    } finally {
      setPending(false)
    }
  }

  async function confirm() {
    if (!selected || selected.field?.control === "text" || pending) {
      return
    }
    if (selected.field?.control === "table" && !table) {
      return
    }
    if (selected.field?.control === "collection" && !collection) {
      return
    }
    setPending(true)
    setError(null)
    setNotice(null)
    const settings = savedSettings(
      selected.id,
      dirty ? description : "",
      topK,
      examples,
      fields,
      toolName,
      nameDirty,
    )
    if (selected.field?.control === "collection") {
      settings.collection = collection
    }
    if (selected.field?.control === "table" && table) {
      settings.sql_base = table.base
      settings.table = table.table
    }
    const editing = editingId
    try {
      if (editing) {
        await api.updateTool(editing, settings)
      } else if (selected.field?.control === "table" && table) {
        await api.addTool(selected.id, undefined, table, settings)
      } else if (selected.field?.control === "collection") {
        await api.addTool(selected.id, collection, undefined, settings)
      } else {
        await api.addTool(selected.id, undefined, undefined, settings)
      }
      setTools(await api.listTools())
      setKindId("")
      setEditingId(null)
      setOpen(false)
      setNotice(editing ? "Инструмент сохранён." : "Инструмент добавлен.")
    } catch (reason) {
      setError(message(reason))
    } finally {
      setPending(false)
    }
  }

  async function remove(id: string) {
    setError(null)
    setNotice(null)
    try {
      await api.removeTool(id)
      setTools(await api.listTools())
      if (editingId === id) {
        setEditingId(null)
        setOpen(false)
      }
      setNotice("Инструмент удалён.")
    } catch (reason) {
      setError(message(reason))
    }
  }

  return (
    <div className="rag">
      {error ? <p className="alert">{error}</p> : null}
      {notice ? <p className="notice">{notice}</p> : null}
      <section className="card" aria-label="Добавить инструмент">
        <h2>Инструменты</h2>
        <ul className="doc-window">
          {tools.length === 0 ? (
            <li className="empty">Инструментов пока нет.</li>
          ) : (
            tools.map((tool) => (
              <li key={tool.id} className="tool-row">
                <span className="tool-title">{title(tool, kinds)}</span>
                <span className="tool-actions">
                  <button type="button" onClick={() => configure(tool)}>
                    Настроить
                  </button>
                  <button type="button" className="danger" onClick={() => void remove(tool.id)}>
                    Удалить
                  </button>
                </span>
              </li>
            ))
          )}
        </ul>
        <button type="button" className="primary" onClick={startAdd}>
          Добавить инструмент
        </button>
        {open ? (
          <>
            <label>
              Вид
              <select
                value={kindId}
                onChange={(event) => chooseKind(event.target.value)}
                disabled={editingId !== null}
              >
                <option value="">Выберите инструмент</option>
                {kinds.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>
            {selected ? (
              <label>
                Название для модели
                <input
                  value={toolName}
                  spellCheck={false}
                  onChange={(event) => {
                    setToolName(event.target.value)
                    setNameDirty(true)
                  }}
                />
              </label>
            ) : null}
            {selected ? (
              <DescriptionEditor
                description={description}
                conditions={conditions}
                pending={pending}
                locked={!editingDescription}
                onUnlock={() => setEditingDescription(true)}
                onDescription={(value) => {
                  setDescription(value)
                  setDirty(true)
                }}
                onConditions={setConditions}
                onImprove={() => void improve()}
              />
            ) : null}
            {selected && hasParameters(selected, parameters) ? (
              <section className="parameters-block" aria-label="Параметры">
                <h3>Параметры</h3>
                {selected.field?.control === "collection" ? (
                  <label>
                    Коллекция
                    <select value={collection} onChange={(event) => setCollection(event.target.value)}>
                      {collections.map((item) => (
                        <option key={item.name} value={item.name}>
                          {item.name}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : null}
                {selected.id === "knowledge_search" ? (
                  <label>
                    top_k
                    <input
                      type="number"
                      min={1}
                      max={50}
                      value={topK}
                      onChange={(event) => setTopK(Number(event.target.value))}
                    />
                  </label>
                ) : null}
                {selected.field?.control === "table" ? (
                  <label>
                    Таблица
                    <select
                      value={tableChoice}
                      onChange={(event) => setTableChoice(event.target.value)}
                    >
                      {tables.map((item) => (
                        <option
                          key={`${item.base}.${item.table}`}
                          value={`${item.base}.${item.table}`}
                        >
                          {`${item.base}.${item.table}`}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : null}
                {selected.field?.control === "text" ? (
                  <label>
                    {selected.field.label}
                    <input value={text} onChange={(event) => setText(event.target.value)} />
                  </label>
                ) : null}
                {selected.id === "create_request" ? (
                  <FieldEditor
                    fieldKey={fieldKey}
                    fieldLabel={fieldLabel}
                    fieldType={fieldType}
                    fieldRequired={fieldRequired}
                    fieldDescription={fieldDescription}
                    fieldOptions={fieldOptions}
                    onKey={setFieldKey}
                    onLabel={setFieldLabel}
                    onType={setFieldType}
                    onRequired={setFieldRequired}
                    onDescription={setFieldDescription}
                    onOptions={setFieldOptions}
                    onAdd={addField}
                  />
                ) : null}
                <Parameters
                  parameters={parameters}
                  onRemove={
                    selected.id === "create_request"
                      ? (name) => setFields((current) => current.filter((field) => field.key !== name))
                      : undefined
                  }
                  empty={selected.id === "create_request" ? "Полей пока нет." : undefined}
                />
              </section>
            ) : null}
            {selected ? (
              <Examples
                kind={selected.id}
                parameters={parameters}
                examples={examples}
                onChange={setExamples}
                onAdd={addExample}
                onGenerate={(index) => void generate(index)}
              />
            ) : null}
            {selected ? (
              <button type="button" className="primary" onClick={() => void confirm()} disabled={pending}>
                Сохранить инструмент
              </button>
            ) : null}
          </>
        ) : null}
      </section>
    </div>
  )
}

function Parameters({
  parameters,
  onRemove,
  empty,
}: {
  parameters: CallParameter[]
  onRemove?: (name: string) => void
  empty?: string
}) {
  if (parameters.length === 0 && !empty) {
    return null
  }
  return (
    <ul className="parameters">
      {parameters.length === 0 ? <li className="empty">{empty}</li> : null}
      {parameters.map((item) => (
        <li key={item.name}>
          <span>{`${item.name} — ${item.type}. ${item.description}`}</span>
          {onRemove ? (
            <button type="button" className="danger" onClick={() => onRemove(item.name)}>
              Удалить
            </button>
          ) : null}
        </li>
      ))}
    </ul>
  )
}

function Examples({
  kind,
  parameters,
  examples,
  onChange,
  onAdd,
  onGenerate,
}: {
  kind: string
  parameters: CallParameter[]
  examples: ToolExample[]
  onChange: (next: ToolExample[]) => void
  onAdd: () => void
  onGenerate: (index: number) => void
}) {
  return (
    <section className="examples" aria-label="Примеры вызова">
      <h3>
        Примеры <span className="few-shots">few shots</span>
      </h3>
      <p className="muted">
        {parameters.length === 0
          ? "few shots: реплики клиента, на которые нужно вызвать инструмент. У вызова нет аргументов."
          : "few shots: вопрос пользователя и то, как модель должна вызвать инструмент."}
      </p>
      {examples.map((item, index) => (
        <div key={index} className="example">
          <label>
            {`Вопрос ${index + 1}`}
            <textarea
              value={item.question}
              onChange={(event) =>
                onChange(
                  examples.map((example, exampleIndex) =>
                    exampleIndex === index ? { ...example, question: event.target.value } : example,
                  ),
                )
              }
            />
          </label>
          {parameters.map((parameter) => (
            <label key={parameter.name}>
              {`${parameter.name} ${index + 1}`}
              <textarea
                value={item.arguments[parameter.name] ?? ""}
                onChange={(event) =>
                  onChange(
                    examples.map((example, exampleIndex) =>
                      exampleIndex === index
                        ? {
                            ...example,
                            arguments: { ...example.arguments, [parameter.name]: event.target.value },
                          }
                        : example,
                    ),
                  )
                }
              />
            </label>
          ))}
          <div className="example-actions">
            {kind === "text2sql" ? (
              <button type="button" onClick={() => onGenerate(index)}>
                {`Сгенерировать ${index + 1}`}
              </button>
            ) : null}
            <button
              type="button"
              className="danger"
              onClick={() => onChange(examples.filter((_, exampleIndex) => exampleIndex !== index))}
            >
              {`Удалить ${index + 1}`}
            </button>
          </div>
        </div>
      ))}
      <button type="button" onClick={onAdd}>
        Добавить пример
      </button>
    </section>
  )
}

function FieldEditor({
  fieldKey,
  fieldLabel,
  fieldType,
  fieldRequired,
  fieldDescription,
  fieldOptions,
  onKey,
  onLabel,
  onType,
  onRequired,
  onDescription,
  onOptions,
  onAdd,
}: {
  fieldKey: string
  fieldLabel: string
  fieldType: StateFieldType
  fieldRequired: boolean
  fieldDescription: string
  fieldOptions: string
  onKey: (value: string) => void
  onLabel: (value: string) => void
  onType: (value: StateFieldType) => void
  onRequired: (value: boolean) => void
  onDescription: (value: string) => void
  onOptions: (value: string) => void
  onAdd: () => void
}) {
  return (
    <div className="field-editor">
      <p className="muted">
        Эти поля агент собирает у гостя. Обязательные становятся обязательными аргументами вызова.
      </p>
      <div className="field-draft">
        <label>
          Ключ
          <input value={fieldKey} onChange={(event) => onKey(event.target.value)} />
        </label>
        <label>
          Подпись
          <input value={fieldLabel} onChange={(event) => onLabel(event.target.value)} />
        </label>
        <label>
          Тип
          <select value={fieldType} onChange={(event) => onType(event.target.value as StateFieldType)}>
            {FIELD_TYPES.map((item) => (
              <option key={item.id} value={item.id}>
                {item.label}
              </option>
            ))}
          </select>
        </label>
        <label>
          Подсказка
          <input value={fieldDescription} onChange={(event) => onDescription(event.target.value)} />
        </label>
        {fieldType === "enum" ? (
          <label>
            Варианты
            <textarea value={fieldOptions} onChange={(event) => onOptions(event.target.value)} />
          </label>
        ) : null}
      </div>
      <div className="field-actions">
        <label className="check">
          <input
            type="checkbox"
            checked={fieldRequired}
            onChange={(event) => onRequired(event.target.checked)}
          />
          Обязательное
        </label>
        <button type="button" onClick={onAdd}>
          Добавить поле
        </button>
      </div>
    </div>
  )
}

function DescriptionEditor({
  description,
  conditions,
  pending,
  locked,
  onUnlock,
  onDescription,
  onConditions,
  onImprove,
}: {
  description: string
  conditions: string
  pending: boolean
  locked: boolean
  onUnlock: () => void
  onDescription: (value: string) => void
  onConditions: (value: string) => void
  onImprove: () => void
}) {
  return (
    <>
      <label>
        Описание
        <textarea
          value={description}
          readOnly={locked}
          onChange={(event) => onDescription(event.target.value)}
        />
      </label>
      {locked ? (
        <button type="button" onClick={onUnlock}>
          Редактировать
        </button>
      ) : (
        <label>
          Улучшить промпт с помощью AI
          <span className="improve-field">
            <textarea
              value={conditions}
              placeholder="Напишите здесь, что нужно улучшить"
              onChange={(event) => onConditions(event.target.value)}
            />
            {conditions.trim() ? (
              <button type="button" className="improve" onClick={onImprove} disabled={pending}>
                Улучшить
              </button>
            ) : null}
          </span>
        </label>
      )}
    </>
  )
}

function previewSettings(
  kind: string,
  topK: number,
  examples: ToolExample[],
  fields: StateField[],
): ToolSettings {
  return {
    ...(kind === "knowledge_search" ? { top_k: topK } : {}),
    examples,
    ...(kind === "create_request" ? { fields } : {}),
  }
}

function savedSettings(
  kind: string,
  description: string,
  topK: number,
  examples: ToolExample[],
  fields: StateField[],
  llmName: string,
  nameChanged: boolean,
): ToolSettings {
  return {
    description,
    ...(nameChanged ? { name: llmName.trim() } : {}),
    ...(kind === "knowledge_search" ? { top_k: topK } : {}),
    examples: examples.filter((item) => item.question.trim() || filled(item)),
    ...(kind === "create_request" ? { fields } : {}),
  }
}

function defaultToolName(kind: string, id = ""): string {
  const prefix = AUTO_NAMES[kind] ?? kind
  if (!id || kind === "end_dialog" || kind === "call_operator") {
    return prefix
  }
  return `${prefix}_${id.slice(0, 8)}`
}

function filled(item: ToolExample): boolean {
  return Object.values(item.arguments).some((value) => value.trim())
}

function hasParameters(kind: ToolKind, parameters: CallParameter[]): boolean {
  return Boolean(kind.field) || kind.id === "create_request" || parameters.length > 0
}

function callParameters(kind: string, fields: StateField[]): CallParameter[] {
  if (kind === "create_request") {
    return fields
      .filter((field) => field.key.trim())
      .map((field) => ({
        name: field.key,
        type: FIELD_TYPES.find((item) => item.id === field.type)?.label ?? field.type,
        description: `${field.description || field.label}, ${field.required ? "обязательно" : "необязательно"}`,
      }))
  }
  return CALL_PARAMETERS[kind] ?? []
}

function splitTable(value: string): SqlTableRef | undefined {
  const separator = value.indexOf(".")
  if (separator <= 0) {
    return undefined
  }
  return { base: value.slice(0, separator), table: value.slice(separator + 1) }
}

function title(tool: AgentTool, kinds: ToolKind[]): string {
  const kind = kinds.find((item) => item.id === tool.kind)
  const label = kind?.label ?? tool.kind
  if (tool.sql_base && tool.table) {
    return `${label}: ${tool.sql_base}.${tool.table}`
  }
  return tool.collection ? `${label}: ${tool.collection}` : label
}

function splitOptions(value: string): string[] {
  return value
    .split("\n")
    .map((item) => item.trim())
    .filter((item) => item.length > 0)
}

function message(reason: unknown): string {
  return reason instanceof Error ? reason.message : "Запрос не выполнен."
}
