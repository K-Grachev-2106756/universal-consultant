import { useState } from "react"

import { AgentId } from "./AgentId"
import {
  generationApi,
  promptApi,
  runApi as defaultApi,
  toolsApi,
  type AgentTool,
  type GenerationSettings,
  type PromptPair,
  type RunApi,
  type RunCall,
  type RunMessage,
} from "./api"

type TranscriptItem =
  | { kind: "user" | "assistant" | "note"; text: string }
  | { kind: "call"; name: string; arguments: Record<string, unknown> }

type DialogTurn = {
  channel: "chat" | "ivr"
  dialog: RunMessage[]
  text: string
  flags: string[]
  calls: RunCall[]
}

type ExportFunction = {
  name: string
  description: string
  parameters: Record<string, unknown>
}

type ExportSnapshot = {
  prompt: PromptPair
  tools: ExportFunction[]
  generation: GenerationSettings
}

const FLAG_LINES: Record<string, string> = {
  ended: "диалог завершен",
  operator: "инициирован перевод на оператора",
  request: "заявка создана",
}

const CLOSING_FLAGS = new Set(["ended", "operator"])

type RunPanelProps = {
  api?: RunApi
  agentId?: string
  loadSnapshot?: () => Promise<ExportSnapshot>
}

export function RunPanel({ api = defaultApi, agentId, loadSnapshot = loadAgentSnapshot }: RunPanelProps) {
  const [items, setItems] = useState<TranscriptItem[]>([])
  const [turns, setTurns] = useState<DialogTurn[]>([])
  const [flags, setFlags] = useState<string[]>([])
  const [channel, setChannel] = useState<"chat" | "ivr">("chat")
  const [draft, setDraft] = useState("")
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)
  const closed = flags.length > 0

  function restart() {
    if (pending) {
      return
    }
    setItems([])
    setTurns([])
    setFlags([])
    setDraft("")
    setError(null)
  }

  async function send() {
    const text = draft.trim()
    if (pending || closed || !text) {
      return
    }
    setPending(true)
    setError(null)
    const next: RunMessage[] = [...history(items), { role: "user", text }]
    try {
      const result = await api.run(next, channel)
      const calls = result.calls ?? []
      const closing = result.flags.filter((flag) => CLOSING_FLAGS.has(flag))
      const notes = result.flags
        .filter((flag) => !CLOSING_FLAGS.has(flag))
        .map((flag) => FLAG_LINES[flag] ?? flag)
      setItems([
        ...items,
        { kind: "user", text },
        ...calls.map((call) => ({ kind: "call" as const, name: call.name, arguments: call.arguments })),
        ...(result.text.trim() ? [{ kind: "assistant" as const, text: result.text }] : []),
        ...notes.map((line) => ({ kind: "note" as const, text: line })),
      ])
      setTurns([
        ...turns,
        {
          channel,
          dialog: next,
          text: result.text,
          flags: result.flags,
          calls,
        },
      ])
      setDraft("")
      setFlags(closing)
    } catch (reason) {
      setError(message(reason))
    } finally {
      setPending(false)
    }
  }

  return (
    <section className="card">
      {agentId ? <AgentId id={agentId} /> : null}
      <div className="chat-stage">
        <ol className="transcript">
          {items.map((item, index) => (
            <li key={`${item.kind}-${index}`} className={item.kind === "call" ? "call" : item.kind}>
              {item.kind === "call" ? callText(item) : item.text}
            </li>
          ))}
          {flags.map((flag) => (
            <li key={flag} className="note">
              {FLAG_LINES[flag] ?? flag}
            </li>
          ))}
        </ol>
        {items.length === 0 && flags.length === 0 ? (
          <p className="chat-empty">Напишите реплику гостя</p>
        ) : null}
      </div>
      <div className="channels" role="group" aria-label="Канал">
        <button type="button" aria-pressed={channel === "chat"} onClick={() => setChannel("chat")}>
          chat
        </button>
        <button type="button" aria-pressed={channel === "ivr"} onClick={() => setChannel("ivr")}>
          ivr
        </button>
      </div>
      <label>
        Сообщение
        <textarea
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          disabled={pending || closed}
        />
      </label>
      {error ? (
        <p className="alert" role="alert">
          {error}
        </p>
      ) : null}
      <div className="run-actions">
        <button type="button" className="primary" onClick={() => void send()} disabled={pending || closed}>
          Отправить
        </button>
        <button type="button" onClick={restart} disabled={pending}>
          Новый диалог
        </button>
        <button
          type="button"
          onClick={() => void exportDialog(turns, loadSnapshot, setError)}
          disabled={pending || turns.length === 0}
        >
          Экспорт диалога
        </button>
      </div>
    </section>
  )
}

async function exportDialog(
  turns: DialogTurn[],
  loadSnapshot: () => Promise<ExportSnapshot>,
  setError: (value: string | null) => void,
) {
  try {
    downloadDialog(turns, await loadSnapshot())
  } catch (reason) {
    setError(message(reason))
  }
}

async function loadAgentSnapshot(): Promise<ExportSnapshot> {
  const [prompt, tools, generation] = await Promise.all([
    promptApi.getPrompt(),
    toolsApi.listTools(),
    generationApi.getGeneration(),
  ])
  return { prompt, tools: tools.map(exportFunction), generation }
}

function downloadDialog(turns: DialogTurn[], snapshot: ExportSnapshot) {
  const blob = new Blob([JSON.stringify(turns.map((turn) => yandexRequest(turn, snapshot)), null, 2)], {
    type: "application/json",
  })
  const url = URL.createObjectURL(blob)
  const link = document.createElement("a")
  link.href = url
  link.download = "dialog.json"
  link.click()
  URL.revokeObjectURL(url)
}

function yandexRequest(turn: DialogTurn, snapshot: ExportSnapshot) {
  const closing = turn.flags.some((flag) => CLOSING_FLAGS.has(flag))
  const messages: object[] = [{ role: "system", text: snapshot.prompt[turn.channel] }]
  for (const item of turn.dialog) {
    messages.push({ role: item.role, text: item.text })
  }
  if (turn.calls.length > 0) {
    const call: { role: "assistant"; text?: string; toolCallList: object } = {
      role: "assistant",
      toolCallList: {
        toolCalls: turn.calls.map((item) => ({
          functionCall: { name: item.name, arguments: item.arguments },
        })),
      },
    }
    if (closing && turn.text.trim()) {
      call.text = turn.text
    }
    messages.push(call)
    for (const item of turn.calls) {
      messages.push({
        role: "user",
        toolResultList: {
          toolResults: [{ functionResult: { name: item.name, content: toolContent(item.result) } }],
        },
      })
    }
  }
  if (!closing && turn.text.trim()) {
    messages.push({ role: "assistant", text: turn.text })
  }
  const completionOptions: Record<string, unknown> = {
    stream: false,
    temperature: snapshot.generation.temperature,
    maxTokens: String(snapshot.generation.max_tokens),
  }
  const mode = snapshot.generation.reasoning_options.mode
  if (mode) {
    completionOptions.reasoningOptions = { mode }
  }
  const body: Record<string, unknown> = { completionOptions, messages }
  if (snapshot.tools.length > 0) {
    body.tools = snapshot.tools.map((tool) => ({ function: tool }))
  }
  return body
}

function exportFunction(tool: AgentTool): ExportFunction {
  return {
    name: tool.name?.trim() || defaultToolName(tool.kind, tool.id),
    description: tool.description?.trim() ?? "",
    parameters: parametersOf(tool),
  }
}

function defaultToolName(kind: string, id: string): string {
  if (kind === "end_dialog" || kind === "call_operator") {
    return kind
  }
  const prefix =
    kind === "knowledge_search"
      ? "search_knowledge"
      : kind === "text2sql"
        ? "query_table"
        : kind === "create_request"
          ? "create_request"
          : kind
  return `${prefix}_${id.slice(0, 8)}`
}

function parametersOf(tool: AgentTool): Record<string, unknown> {
  if (tool.kind === "knowledge_search") {
    return {
      type: "object",
      properties: { user_query: { type: "string", description: "Текст запроса к базе знаний" } },
      required: ["user_query"],
    }
  }
  if (tool.kind === "text2sql") {
    return {
      type: "object",
      properties: { sql: { type: "string", description: "Один читающий SQL-запрос к этой таблице" } },
      required: ["sql"],
    }
  }
  if (tool.kind === "create_request") {
    const properties: Record<string, unknown> = {}
    const required: string[] = []
    for (const field of tool.fields ?? []) {
      const schema: Record<string, unknown> = {
        type: field.type === "integer" ? "integer" : "string",
        description: field.description || field.label,
      }
      if (field.type === "enum") {
        schema.enum = field.options
      }
      properties[field.key] = schema
      if (field.required) {
        required.push(field.key)
      }
    }
    return { type: "object", properties, required }
  }
  return { type: "object", properties: {} }
}

function toolContent(result: unknown): string {
  return typeof result === "string" ? result : JSON.stringify(result ?? null)
}

function history(items: TranscriptItem[]): RunMessage[] {
  return items.flatMap((item) =>
    item.kind === "user" || item.kind === "assistant" ? [{ role: item.kind, text: item.text }] : [],
  )
}

function callText(call: RunCall): string {
  const lines = Object.entries(call.arguments).map(([key, value]) =>
    `${key}: ${typeof value === "string" ? value : JSON.stringify(value)}`,
  )
  return lines.length === 0 ? call.name : `${call.name}\n${lines.join("\n")}`
}

function message(reason: unknown): string {
  return reason instanceof Error ? reason.message : "Запрос не выполнен."
}
