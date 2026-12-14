import { useState } from "react"

import type { Feature } from "./features"
import { RunPanel } from "./RunPanel"

type FeatureScreenProps = {
  items: Feature[]
  agentName?: string
  agentId?: string
  onBack?: () => void
}

export function FeatureScreen({ items, agentName, agentId, onBack }: FeatureScreenProps) {
  const [activeId, setActiveId] = useState(items[0]?.id ?? "")
  const active = items.find((item) => item.id === activeId) ?? items[0]
  const run = items.find((item) => item.id === "run")

  return (
    <main className="screen">
      <header className="screen-header">
        {onBack ? (
          <button type="button" className="back" onClick={onBack}>
            К списку агентов
          </button>
        ) : null}
        <p className="eyebrow">Универсальный консультант</p>
        <h1>Настройка агента</h1>
        {agentName ? <p className="agent-name">{agentName}</p> : null}
      </header>
      <div className="screen-body">
        <nav className="feature-list" aria-label="Фичи">
          <p className="nav-caption">Разделы</p>
          {items.map((item) => (
            <button
              key={item.id}
              type="button"
              className={item.id === active?.id ? "feature active" : "feature"}
              aria-pressed={item.id === active?.id}
              onClick={() => setActiveId(item.id)}
            >
              {item.title}
            </button>
          ))}
        </nav>
        <section className="feature-panel">
          {run ? (
            <div hidden={active?.id !== "run"}>
              <RunPanel agentId={agentId} />
            </div>
          ) : null}
          {active && active.id !== "run" ? <active.Panel /> : null}
        </section>
      </div>
    </main>
  )
}
