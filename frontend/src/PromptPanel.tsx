import { useEffect, useState } from "react"

import { promptApi as defaultApi, type PromptApi } from "./api"

type Channel = "chat" | "ivr"

type PromptPanelProps = {
  api?: PromptApi
}

export function PromptPanel({ api = defaultApi }: PromptPanelProps) {
  const [channel, setChannel] = useState<Channel>("chat")
  const [chat, setChat] = useState("")
  const [ivr, setIvr] = useState("")
  const [conditions, setConditions] = useState("")
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [pending, setPending] = useState(false)
  const prompt = channel === "chat" ? chat : ivr

  useEffect(() => {
    let cancelled = false
    void api
      .getPrompt()
      .then((pair) => {
        if (!cancelled) {
          setChat(pair.chat)
          setIvr(pair.ivr)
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
  }, [api])

  function editPrompt(value: string) {
    if (channel === "chat") {
      setChat(value)
      return
    }
    setIvr(value)
  }

  async function confirm() {
    if (pending) {
      return
    }
    setPending(true)
    setError(null)
    setNotice(null)
    try {
      const saved = await api.confirmPrompt(chat, ivr)
      setChat(saved.chat)
      setIvr(saved.ivr)
      setNotice("Промпт сохранён.")
    } catch (reason) {
      setError(message(reason))
    } finally {
      setPending(false)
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
      const revised = await api.improvePrompt(chat, ivr, conditions)
      setChat(revised.chat)
      setIvr(revised.ivr)
    } catch (reason) {
      setError(message(reason))
    } finally {
      setPending(false)
    }
  }

  return (
    <section className="card">
      <div className="channels" role="group" aria-label="Канал">
        <button type="button" aria-pressed={channel === "chat"} onClick={() => setChannel("chat")}>
          chat
        </button>
        <button type="button" aria-pressed={channel === "ivr"} onClick={() => setChannel("ivr")}>
          ivr
        </button>
      </div>
      <label>
        Системный промпт
        <textarea value={prompt} onChange={(event) => editPrompt(event.target.value)} />
      </label>
      {channel === "ivr" ? (
        <p className="muted">
          В ответе гостю только точка, запятая и вопросительный знак. Без эмодзи.
        </p>
      ) : null}
      <label>
        Улучшить промпт с помощью AI
        <span className="improve-field">
          <textarea
            value={conditions}
            placeholder="Напишите здесь, что нужно улучшить"
            onChange={(event) => setConditions(event.target.value)}
          />
          {conditions.trim() ? (
            <button
              type="button"
              className="improve"
              onClick={() => void improve()}
              disabled={pending}
            >
              Улучшить
            </button>
          ) : null}
        </span>
      </label>
      {error ? (
        <p className="alert" role="alert">
          {error}
        </p>
      ) : null}
      {notice ? <p className="notice">{notice}</p> : null}
      <button type="button" className="primary" onClick={() => void confirm()} disabled={pending}>
        Подтвердить
      </button>
    </section>
  )
}

function message(reason: unknown): string {
  return reason instanceof Error ? reason.message : "Запрос не выполнен."
}
