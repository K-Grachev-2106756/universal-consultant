import { useState } from "react"

type AgentIdProps = {
  id: string
}

export function AgentId({ id }: AgentIdProps) {
  const [copied, setCopied] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function copy() {
    try {
      await navigator.clipboard.writeText(id)
      setCopied(true)
      setError(null)
    } catch {
      setCopied(false)
      setError("Не удалось скопировать.")
    }
  }

  return (
    <p className="agent-id">
      <span>ID</span>
      <code>{id}</code>
      <button type="button" className={copied ? "link done" : "link"} onClick={() => void copy()}>
        {copied ? "Скопировано" : "Скопировать"}
      </button>
      {error ? (
        <span className="alert" role="alert">
          {error}
        </span>
      ) : null}
    </p>
  )
}
