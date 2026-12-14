import { useEffect, useState } from "react"

import { AgentId } from "./AgentId"
import { agentsApi, type AgentSummary } from "./api"

type AgentHomeProps = {
  onOpen: (agent: AgentSummary) => void
}

export function AgentHome({ onOpen }: AgentHomeProps) {
  const [agents, setAgents] = useState<AgentSummary[]>([])
  const [loaded, setLoaded] = useState(false)
  const [name, setName] = useState("")
  const [error, setError] = useState<string | null>(null)
  const [pending, setPending] = useState(false)
  const [removing, setRemoving] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    agentsApi
      .list()
      .then((items) => {
        if (active) {
          setAgents(items)
          setLoaded(true)
        }
      })
      .catch((reason: unknown) => {
        if (active) {
          setError(message(reason))
          setLoaded(true)
        }
      })
    return () => {
      active = false
    }
  }, [])

  async function remove(agent: AgentSummary) {
    if (removing) {
      return
    }
    setRemoving(agent.id)
    setError(null)
    try {
      await agentsApi.remove(agent.id)
      setAgents((items) => items.filter((item) => item.id !== agent.id))
    } catch (reason) {
      setError(message(reason))
    } finally {
      setRemoving(null)
    }
  }

  async function create() {
    const text = name.trim()
    if (pending || !text) {
      return
    }
    setPending(true)
    setError(null)
    try {
      onOpen(await agentsApi.create(text))
    } catch (reason) {
      setError(message(reason))
    } finally {
      setPending(false)
    }
  }

  return (
    <main className="screen">
      <header className="screen-header">
        <p className="eyebrow">Универсальный консультант</p>
        <h1>Агенты</h1>
        <p className="lede">Один агент на всех заказчиков. Данные подключаются отдельно.</p>
      </header>
      {error ? (
        <p className="alert" role="alert">
          {error}
        </p>
      ) : null}
      <div className="agent-home">
        <form
          className="card"
          onSubmit={(event) => {
            event.preventDefault()
            void create()
          }}
        >
          <h2>Новый агент</h2>
          <label>
            Имя
            <input value={name} onChange={(event) => setName(event.target.value)} />
          </label>
          <button type="submit" className="primary" disabled={pending}>
            Создать
          </button>
        </form>
        <section className="card">
          <h2>Имеющиеся агенты</h2>
          {loaded && agents.length === 0 ? (
            <p className="muted">Агентов пока нет.</p>
          ) : (
            <ul className="agent-list">
              {agents.map((agent) => (
                <AgentRow
                  key={agent.id}
                  agent={agent}
                  removing={removing === agent.id}
                  onOpen={onOpen}
                  onRemove={() => void remove(agent)}
                  onRenamed={(saved) =>
                    setAgents((items) => items.map((item) => (item.id === saved.id ? saved : item)))
                  }
                  onError={setError}
                />
              ))}
            </ul>
          )}
        </section>
      </div>
    </main>
  )
}

function AgentRow({
  agent,
  removing,
  onOpen,
  onRemove,
  onRenamed,
  onError,
}: {
  agent: AgentSummary
  removing: boolean
  onOpen: (agent: AgentSummary) => void
  onRemove: () => void
  onRenamed: (agent: AgentSummary) => void
  onError: (message: string | null) => void
}) {
  const [name, setName] = useState(agent.name)
  const [pending, setPending] = useState(false)
  const text = name.trim()

  async function save() {
    if (pending || !text || text === agent.name) {
      return
    }
    setPending(true)
    onError(null)
    try {
      const saved = await agentsApi.rename(agent.id, text)
      setName(saved.name)
      onRenamed(saved)
    } catch (reason) {
      onError(message(reason))
    } finally {
      setPending(false)
    }
  }

  return (
    <li className="agent-row">
      <form
        onSubmit={(event) => {
          event.preventDefault()
          void save()
        }}
      >
        <label>
          Название
          <input
            aria-label={`Название ${agent.name}`}
            value={name}
            onChange={(event) => setName(event.target.value)}
          />
        </label>
        <button type="submit" disabled={pending || !text || text === agent.name}>
          Сохранить название
        </button>
      </form>
      <AgentId id={agent.id} />
      <span className="agent-actions">
        <button
          type="button"
          className="primary"
          aria-label={`Редактировать ${agent.name}`}
          onClick={() => onOpen(agent)}
        >
          Редактировать
        </button>
        <button
          type="button"
          className="danger"
          aria-label={`Удалить ${agent.name}`}
          onClick={onRemove}
          disabled={removing}
        >
          Удалить
        </button>
      </span>
    </li>
  )
}

function message(reason: unknown): string {
  return reason instanceof Error ? reason.message : "Запрос не выполнен."
}
