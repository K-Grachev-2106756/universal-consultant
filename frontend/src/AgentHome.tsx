import { useEffect, useState } from "react"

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
          <button type="submit" disabled={pending}>
            Создать
          </button>
        </form>
        <section className="card">
          <h2>Имеющиеся агенты</h2>
          {loaded && agents.length === 0 ? (
            <p>Агентов пока нет.</p>
          ) : (
            <ul className="agent-list">
              {agents.map((agent) => (
                <li key={agent.id} className="agent-row">
                  <span>{agent.name}</span>
                  <span className="agent-actions">
                    <button
                      type="button"
                      aria-label={`Редактировать ${agent.name}`}
                      onClick={() => onOpen(agent)}
                    >
                      Редактировать
                    </button>
                    <button
                      type="button"
                      aria-label={`Удалить ${agent.name}`}
                      onClick={() => void remove(agent)}
                      disabled={removing === agent.id}
                    >
                      Удалить
                    </button>
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </main>
  )
}

function message(reason: unknown): string {
  return reason instanceof Error ? reason.message : "Запрос не выполнен."
}
