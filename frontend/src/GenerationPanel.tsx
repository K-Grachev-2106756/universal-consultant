import { useEffect, useState } from "react"

import {
  generationApi as defaultApi,
  type GenerationApi,
  type GenerationSettings,
  type ReasoningMode,
} from "./api"

const initial: GenerationSettings = {
  temperature: 0,
  max_tokens: 2000,
  reasoning_options: { mode: "" },
}

const REASONING_MODES: { value: ReasoningMode; label: string }[] = [
  { value: "", label: "по умолчанию модели" },
  { value: "DISABLED", label: "DISABLED" },
  { value: "ENABLED_HIDDEN", label: "ENABLED_HIDDEN" },
]

type GenerationPanelProps = {
  api?: GenerationApi
}

export function GenerationPanel({ api = defaultApi }: GenerationPanelProps) {
  const [settings, setSettings] = useState<GenerationSettings>(initial)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [pending, setPending] = useState(false)

  useEffect(() => {
    let cancelled = false
    void api
      .getGeneration()
      .then((loaded) => {
        if (!cancelled) {
          setSettings(loaded)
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

  async function confirm() {
    if (pending) {
      return
    }
    setPending(true)
    setError(null)
    setNotice(null)
    try {
      setSettings(await api.saveGeneration(settings))
      setNotice("Параметры сохранены.")
    } catch (reason) {
      setError(message(reason))
    } finally {
      setPending(false)
    }
  }

  return (
    <section className="card">
      <h2>Параметры генерации</h2>
      <NumberField
        label="temperature"
        value={settings.temperature}
        min={0}
        max={1}
        step={0.1}
        onChange={(value) => setSettings((current) => ({ ...current, temperature: value }))}
      />
      <NumberField
        label="max_tokens"
        value={settings.max_tokens}
        min={1}
        step={1}
        onChange={(value) => setSettings((current) => ({ ...current, max_tokens: value }))}
      />
      <label>
        reasoning_options.mode
        <select
          value={settings.reasoning_options.mode}
          onChange={(event) =>
            setSettings((current) => ({
              ...current,
              reasoning_options: { mode: event.target.value as ReasoningMode },
            }))
          }
        >
          {REASONING_MODES.map((item) => (
            <option key={item.value || "default"} value={item.value}>
              {item.label}
            </option>
          ))}
        </select>
      </label>
      <p className="muted">
        DISABLED выключает рассуждения. ENABLED_HIDDEN включает их и не показывает ход
        рассуждения.
      </p>
      {error ? (
        <p className="alert" role="alert">
          {error}
        </p>
      ) : null}
      {notice ? <p className="notice">{notice}</p> : null}
      <button type="button" className="primary" onClick={() => void confirm()} disabled={pending}>
        Сохранить
      </button>
    </section>
  )
}

function NumberField({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string
  value: number
  min: number
  max?: number
  step: number
  onChange: (value: number) => void
}) {
  return (
    <label>
      {label}
      <input
        type="number"
        value={Number.isFinite(value) ? value : ""}
        min={min}
        max={max}
        step={step}
        onChange={(event) => {
          const next = event.target.valueAsNumber
          if (Number.isFinite(next)) {
            onChange(next)
          }
        }}
      />
    </label>
  )
}

function message(reason: unknown): string {
  return reason instanceof Error ? reason.message : "Запрос не выполнен."
}
