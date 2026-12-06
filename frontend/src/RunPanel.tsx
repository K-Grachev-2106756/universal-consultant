import { useState } from "react"

import { AgentId } from "./AgentId"
import { runApi as defaultApi, type RunApi, type RunCall, type RunMessage } from "./api"

type TranscriptItem =
  | { kind: "user" | "assistant"; text: string }
  | { kind: "call"; name: string; arguments: Record<string, unknown> }

const FLAG_LINES: Record<string, string> = {
  ended: "диалог завершен",
  operator: "инициирован перевод на оператора",
}

type RunPanelProps = {
  api?: RunApi
  agentId?: string
}

export function RunPanel({ api = defaultApi, agentId }: RunPanelProps) {
  const [items, setItems] = useState<TranscriptItem[]>([])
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
      setItems([
        ...items,
        { kind: "user", text },
        ...calls.map((call) => ({ kind: "call" as const, name: call.name, arguments: call.arguments })),
        ...(result.text.trim() ? [{ kind: "assistant" as const, text: result.text }] : []),
      ])
      setDraft("")
      setFlags(result.flags)
    } catch (reason) {
      setError(message(reason))
    } finally {
      setPending(false)
    }
  }

  return (
    <section className="card">
      {agentId ? <AgentId id={agentId} /> : null}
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
        <button type="button" onClick={() => void send()} disabled={pending || closed}>
          Отправить
        </button>
        <button type="button" onClick={restart} disabled={pending}>
          Новый диалог
        </button>
      </div>
    </section>
  )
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
