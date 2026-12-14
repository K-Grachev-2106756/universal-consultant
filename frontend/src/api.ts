export type Collection = {
  name: string
  vector_size: number
  distance: "cosine" | "euclid" | "dot"
  hnsw_m: number
  hnsw_ef_construct: number
  max_tokens: number
  overlap: number
  points_count: number
  description: string
}

export type CreateCollection = {
  name: string
  distance: Collection["distance"]
  max_tokens: number
  overlap: number
}

export type DocumentHit = {
  document_name: string
  text: string
}

export type ToolExample = {
  question: string
  arguments: Record<string, string>
}

export type ToolSettings = {
  description?: string
  name?: string
  top_k?: number
  examples?: ToolExample[]
  fields?: StateField[]
  collection?: string
  sql_base?: string
  table?: string
}

export type AgentTool = {
  id: string
  kind: string
  collection: string | null
  sql_base?: string | null
  table?: string | null
  description?: string
  name?: string
  top_k?: number | null
  examples?: ToolExample[]
  fields?: StateField[]
}

export type SqlColumn = {
  name: string
  type: string
  description: string
}

export type SqlExample = {
  question: string
  sql: string
}

export type SqlTableInfo = {
  name: string
  marked: boolean
  columns: SqlColumn[]
  examples: SqlExample[]
}

export type SqlBase = {
  name: string
  tables: SqlTableInfo[]
}

export type SqlTableRef = {
  base: string
  table: string
}

export type SqlRow = Record<string, string | number | boolean | null>

export type SqlPreviewTable = {
  name: string
  rows: SqlRow[]
}

export type SqlApi = {
  listBases: () => Promise<SqlBase[]>
  createBase: (name: string, files: File[], separator: string) => Promise<SqlBase>
  saveColumn: (
    base: string,
    table: string,
    column: string,
    type: string,
    description: string,
  ) => Promise<SqlBase>
  deleteBase: (name: string) => Promise<void>
  preview: (name: string) => Promise<SqlPreviewTable[]>
  query: (name: string, sql: string) => Promise<SqlRow[]>
  saveExamples: (base: string, table: string, examples: SqlExample[]) => Promise<SqlBase>
  generateExample: (base: string, table: string, question: string) => Promise<string>
}

export type ToolsApi = {
  listTools: () => Promise<AgentTool[]>
  addTool: (
    kind: string,
    collection?: string,
    table?: SqlTableRef,
    settings?: ToolSettings,
  ) => Promise<AgentTool>
  updateTool: (id: string, settings: ToolSettings) => Promise<AgentTool>
  removeTool: (id: string) => Promise<void>
  listCollections: () => Promise<Collection[]>
  listTables: () => Promise<SqlTableRef[]>
  previewDescription: (
    kind: string,
    collection?: string,
    table?: SqlTableRef,
    settings?: ToolSettings,
  ) => Promise<string>
  improveDescription: (description: string, conditions: string) => Promise<string>
  listRequests: () => Promise<StoredRequest[]>
  generateSql: (
    base: string,
    table: string,
    question: string,
    examples?: ToolExample[],
  ) => Promise<string>
}

export type RagApi = {
  listCollections: () => Promise<Collection[]>
  createCollection: (body: CreateCollection) => Promise<Collection>
  deleteCollection: (name: string) => Promise<void>
  selectCollection: (name: string) => Promise<void>
  selectedCollection: () => Promise<string | null>
  embeddingDimension: () => Promise<number>
  listDocuments: (name: string) => Promise<string[]>
  upload: (name: string, file: File) => Promise<void>
  deleteDocument: (name: string, documentName: string) => Promise<void>
  updateDescription: (name: string, description: string) => Promise<Collection>
  search: (name: string, query: string, limit: number) => Promise<DocumentHit[]>
}

let boundAgentId: string | null = null

export function bindAgent(id: string | null) {
  boundAgentId = id
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  if (boundAgentId) {
    headers.set("X-Agent-Id", boundAgentId)
  }
  const response = await fetch(`/api${path}`, { ...init, headers })
  if (!response.ok) {
    const body = (await response.json().catch(() => null)) as { detail?: string } | null
    throw new Error(body?.detail ?? "Запрос не выполнен.")
  }
  if (response.status === 204) {
    return undefined as T
  }
  return (await response.json()) as T
}

export const api: RagApi = {
  listCollections: () => request<Collection[]>("/collections"),
  createCollection: (body) =>
    request<Collection>("/collections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  deleteCollection: (name) =>
    request<void>(`/collections/${encodeURIComponent(name)}`, { method: "DELETE" }),
  selectCollection: (name) =>
    request<void>("/agent/rag-collection", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  selectedCollection: async () => {
    const body = await request<{ name: string | null }>("/agent/rag-collection")
    return body.name
  },
  embeddingDimension: async () => {
    const body = await request<{ dimension: number }>("/embedding-dimension")
    return body.dimension
  },
  listDocuments: (name) => request<string[]>(`/collections/${encodeURIComponent(name)}/documents`),
  upload: async (name, file) => {
    const form = new FormData()
    form.append("file", file)
    await request(`/collections/${encodeURIComponent(name)}/documents`, {
      method: "POST",
      body: form,
    })
  },
  deleteDocument: (name, documentName) =>
    request<void>(
      `/collections/${encodeURIComponent(name)}/documents/${encodeURIComponent(documentName)}`,
      { method: "DELETE" },
    ),
  updateDescription: (name, description) =>
    request<Collection>(`/collections/${encodeURIComponent(name)}/description`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ description }),
    }),
  search: (name, query, limit) =>
    request<DocumentHit[]>(`/collections/${encodeURIComponent(name)}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, limit }),
    }),
}

export type PromptPair = {
  chat: string
  ivr: string
}

export type PromptApi = {
  getPrompt: () => Promise<PromptPair>
  confirmPrompt: (chat: string, ivr: string) => Promise<PromptPair>
  improvePrompt: (chat: string, ivr: string, conditions: string) => Promise<PromptPair>
}

export const sqlApi: SqlApi = {
  listBases: () => request<SqlBase[]>("/sql-bases"),
  createBase: async (name, files, separator) => {
    const form = new FormData()
    form.append("name", name)
    form.append("separator", separator)
    for (const file of files) {
      form.append("files", file)
    }
    return request<SqlBase>("/sql-bases", { method: "POST", body: form })
  },
  saveColumn: (base, table, column, type, description) =>
    request<SqlBase>(
      `/sql-bases/${encodeURIComponent(base)}/tables/${encodeURIComponent(table)}/columns/${encodeURIComponent(column)}`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ type, description }),
      },
    ),
  deleteBase: (name) => request<void>(`/sql-bases/${encodeURIComponent(name)}`, { method: "DELETE" }),
  preview: (name) => request<SqlPreviewTable[]>(`/sql-bases/${encodeURIComponent(name)}/preview`),
  query: (name, sql) =>
    request<SqlRow[]>(`/sql-bases/${encodeURIComponent(name)}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sql }),
    }),
  saveExamples: (base, table, examples) =>
    request<SqlBase>(
      `/sql-bases/${encodeURIComponent(base)}/tables/${encodeURIComponent(table)}/examples`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ examples }),
      },
    ),
  generateExample: async (base, table, question) => {
    const body = await request<{ sql: string }>(
      `/sql-bases/${encodeURIComponent(base)}/tables/${encodeURIComponent(table)}/examples/generate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
      },
    )
    return body.sql
  },
}

function settingsBody(settings?: ToolSettings): Record<string, unknown> {
  if (!settings) {
    return {}
  }
  return {
    ...(settings.description !== undefined ? { description: settings.description } : {}),
    ...(settings.name !== undefined ? { name: settings.name } : {}),
    ...(settings.top_k !== undefined ? { top_k: settings.top_k } : {}),
    ...(settings.examples !== undefined ? { examples: settings.examples } : {}),
    ...(settings.fields !== undefined ? { fields: settings.fields } : {}),
    ...(settings.collection !== undefined ? { collection: settings.collection } : {}),
    ...(settings.sql_base !== undefined ? { sql_base: settings.sql_base } : {}),
    ...(settings.table !== undefined ? { table: settings.table } : {}),
  }
}

function targetBody(kind: string, collection?: string, table?: SqlTableRef, settings?: ToolSettings) {
  return {
    kind,
    ...(table ? { sql_base: table.base, table: table.table } : {}),
    ...(collection !== undefined ? { collection } : {}),
    ...settingsBody(settings),
  }
}

export const toolsApi: ToolsApi = {
  listTools: () => request<AgentTool[]>("/agent/tools"),
  addTool: (kind, collection, table, settings) =>
    request<AgentTool>("/agent/tools", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(targetBody(kind, collection, table, settings)),
    }),
  updateTool: (id, settings) =>
    request<AgentTool>(`/agent/tools/${encodeURIComponent(id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settingsBody(settings)),
    }),
  removeTool: (id) => request<void>(`/agent/tools/${encodeURIComponent(id)}`, { method: "DELETE" }),
  listCollections: () => request<Collection[]>("/collections"),
  listTables: async () => {
    const bases = await request<SqlBase[]>("/sql-bases")
    return bases.flatMap((base) =>
      base.tables
        .filter((table) => table.marked)
        .map((table) => ({ base: base.name, table: table.name })),
    )
  },
  previewDescription: async (kind, collection, table, settings) => {
    const body = await request<{ description: string }>("/agent/tools/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(targetBody(kind, collection, table, settings)),
    })
    return body.description
  },
  improveDescription: async (description, conditions) => {
    const body = await request<{ description: string }>("/agent/tools/improve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ description, conditions }),
    })
    return body.description
  },
  listRequests: async () => {
    const body = await request<{ requests: StoredRequest[] }>("/agent/requests")
    return body.requests
  },
  generateSql: async (base, table, question, examples) => {
    const body = await request<{ sql: string }>(
      `/sql-bases/${encodeURIComponent(base)}/tables/${encodeURIComponent(table)}/examples/generate`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          examples: (examples ?? []).map((item) => ({
            question: item.question,
            sql: item.arguments.sql ?? "",
          })),
        }),
      },
    )
    return body.sql
  },
}

export type StateFieldType = "string" | "date" | "time" | "phone" | "integer" | "enum"

export type StateField = {
  key: string
  label: string
  type: StateFieldType
  required: boolean
  description: string
  options: string[]
}

export type StoredRequest = {
  id: string
  values: Record<string, string | number>
}

export type StateApi = {
  getState: () => Promise<StateField[]>
  saveState: (fields: StateField[]) => Promise<StateField[]>
  listRequests: () => Promise<StoredRequest[]>
}

export const stateApi: StateApi = {
  getState: async () => {
    const body = await request<{ fields: StateField[] }>("/agent/state")
    return body.fields
  },
  saveState: async (fields) => {
    const body = await request<{ fields: StateField[] }>("/agent/state", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fields }),
    })
    return body.fields
  },
  listRequests: async () => {
    const body = await request<{ requests: StoredRequest[] }>("/agent/requests")
    return body.requests
  },
}

export type RunMessage = {
  role: "user" | "assistant"
  text: string
}

export type RunCall = {
  name: string
  arguments: Record<string, unknown>
  result?: unknown
}

export type RunResult = {
  text: string
  flags: string[]
  calls?: RunCall[]
}

export type RunApi = {
  run: (messages: RunMessage[], channel?: "chat" | "ivr") => Promise<RunResult>
}

export const runApi: RunApi = {
  run: (messages, channel = "chat") =>
    request<RunResult>("/agent/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages, channel }),
    }),
}

type PromptBody = {
  chat?: string
  ivr?: string
  prompt?: string
}

function pair(body: PromptBody): PromptPair {
  return {
    chat: body.chat ?? body.prompt ?? "",
    ivr: body.ivr ?? "",
  }
}

export type AgentSummary = {
  id: string
  name: string
}

export const agentsApi = {
  list: () => request<AgentSummary[]>("/agents"),
  create: (name: string) =>
    request<AgentSummary>("/agents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  rename: (id: string, name: string) =>
    request<AgentSummary>(`/agents/${encodeURIComponent(id)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  remove: (id: string) =>
    request<void>(`/agents/${encodeURIComponent(id)}`, { method: "DELETE" }),
}

export type ReasoningMode = "" | "DISABLED" | "ENABLED_HIDDEN"

export type GenerationSettings = {
  temperature: number
  max_tokens: number
  reasoning_options: { mode: ReasoningMode }
}

export type GenerationApi = {
  getGeneration: () => Promise<GenerationSettings>
  saveGeneration: (settings: GenerationSettings) => Promise<GenerationSettings>
}

export const generationApi: GenerationApi = {
  getGeneration: () => request<GenerationSettings>("/agent/generation"),
  saveGeneration: (settings) =>
    request<GenerationSettings>("/agent/generation", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settings),
    }),
}

export const promptApi: PromptApi = {
  getPrompt: async () => pair(await request<PromptBody>("/agent/prompt")),
  confirmPrompt: async (chat, ivr) =>
    pair(
      await request<PromptBody>("/agent/prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ chat, ivr }),
      }),
    ),
  improvePrompt: async (chat, ivr, conditions) =>
    pair(
      await request<PromptBody>("/agent/prompt/improve", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ chat, ivr, conditions }),
      }),
    ),
}
