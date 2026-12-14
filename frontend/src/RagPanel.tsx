import { useEffect, useState, type FormEvent } from "react"

import {
  api as defaultApi,
  sqlApi as defaultSql,
  type Collection,
  type DocumentHit,
  type RagApi,
  type SqlApi,
} from "./api"
import { SqlPanel } from "./SqlPanel"

type RagPanelProps = {
  api?: RagApi
  sql?: SqlApi
}

const DISTANCES = [
  { value: "cosine", label: "Косинус" },
  { value: "euclid", label: "Евклидово" },
  { value: "dot", label: "Скалярное" },
] as const

export function RagPanel({ api = defaultApi, sql = defaultSql }: RagPanelProps) {
  const [source, setSource] = useState<"rag" | "sql">("rag")
  const [collections, setCollections] = useState<Collection[]>([])
  const [working, setWorking] = useState<string | null>(null)
  const [dimension, setDimension] = useState<number | null>(null)
  const [documents, setDocuments] = useState<string[]>([])
  const [pending, setPending] = useState<File[]>([])
  const [removed, setRemoved] = useState<string[]>([])
  const [name, setName] = useState("")
  const [distance, setDistance] = useState<(typeof DISTANCES)[number]["value"]>("cosine")
  const [maxTokens, setMaxTokens] = useState(512)
  const [overlap, setOverlap] = useState(64)
  const [query, setQuery] = useState("")
  const [topK, setTopK] = useState(5)
  const [description, setDescription] = useState("")
  const [hits, setHits] = useState<DocumentHit[]>([])
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const savedDescription = collections.find((item) => item.name === working)?.description ?? ""
  const descriptionDirty = description.trim() !== savedDescription.trim()
  const dirty = pending.length > 0 || removed.length > 0 || descriptionDirty

  async function reload(preferred?: string) {
    const [nextCollections, size] = await Promise.all([
      api.listCollections(),
      api.embeddingDimension(),
    ])
    setCollections(nextCollections)
    setDimension(typeof size === "number" ? size : null)
    const known = preferred ?? working
    const stillThere = nextCollections.some((item) => item.name === known)
    const fallback = stillThere ? known : (nextCollections[0]?.name ?? null)
    setWorking(fallback)
    setPending([])
    setRemoved([])
    setDocuments(fallback ? await api.listDocuments(fallback) : [])
  }

  useEffect(() => {
    void reload().catch((reason: unknown) => setError(message(reason)))
  }, [])

  useEffect(() => {
    setDescription(savedDescription)
  }, [working, savedDescription])

  async function choose(next: string) {
    setWorking(next)
    setPending([])
    setRemoved([])
    setHits([])
    setError(null)
    setNotice(null)
    setDocuments(await api.listDocuments(next))
  }

  async function onCreate(event: FormEvent) {
    event.preventDefault()
    setError(null)
    setNotice(null)
    try {
      const created = await api.createCollection({
        name: name.trim(),
        distance,
        max_tokens: maxTokens,
        overlap,
      })
      setName("")
      setMaxTokens(512)
      setOverlap(64)
      await reload(created.name)
    } catch (reason) {
      setError(message(reason))
    }
  }

  function addFiles(files: File[]) {
    if (files.length === 0) {
      return
    }
    setPending((current) => [...current, ...files])
    setError(null)
    setNotice(null)
  }

  function dropPending(file: File) {
    setPending((current) => current.filter((item) => item !== file))
  }

  function toggleRemoved(documentName: string) {
    setRemoved((current) =>
      current.includes(documentName)
        ? current.filter((item) => item !== documentName)
        : [...current, documentName],
    )
  }

  async function onUpdate() {
    if (!working) {
      return
    }
    const names = pending.map((file) => file.name)
    if (new Set(names).size !== names.length) {
      setNotice(null)
      setError("Файлы с одинаковым именем.")
      return
    }
    const text = description.trim()
    if (!text) {
      setNotice(null)
      setError("Опишите, какие документы лежат в коллекции.")
      return
    }
    setError(null)
    setNotice(null)
    try {
      if (text !== savedDescription.trim()) {
        const updated = await api.updateDescription(working, text)
        setCollections((current) =>
          current.map((item) => (item.name === working ? updated : item)),
        )
      }
    } catch (reason) {
      setError(message(reason))
      return
    }
    const uploaded: File[] = []
    let updateError: string | null = null
    try {
      for (const file of pending) {
        await api.upload(working, file)
        uploaded.push(file)
      }
      for (const documentName of removed) {
        await api.deleteDocument(working, documentName)
      }
    } catch (reason) {
      updateError = message(reason)
    }
    const uploadStopped = uploaded.length < pending.length
    setPending((current) => current.filter((file) => !uploaded.includes(file)))
    if (!uploadStopped) {
      setRemoved([])
    }
    setDocuments(await api.listDocuments(working))
    if (updateError) {
      setError(updateError)
      return
    }
    setNotice("Коллекция обновлена.")
  }

  async function onSearch(event: FormEvent) {
    event.preventDefault()
    if (!working) {
      return
    }
    setError(null)
    setNotice(null)
    try {
      setHits(await api.search(working, query, topK))
    } catch (reason) {
      setHits([])
      setError(message(reason))
    }
  }

  async function onDeleteCollection() {
    if (!working) {
      return
    }
    setError(null)
    setNotice(null)
    try {
      await api.deleteCollection(working)
      setHits([])
      await reload()
    } catch (reason) {
      setError(message(reason))
    }
  }

  return (
    <div className="rag">
      <label>
        Тип базы
        <select
          value={source}
          onChange={(event) => {
            setSource(event.target.value === "sql" ? "sql" : "rag")
            setError(null)
            setNotice(null)
          }}
        >
          <option value="rag">RAG</option>
          <option value="sql">SQL</option>
        </select>
      </label>
      {source === "sql" ? (
        <SqlPanel api={sql} />
      ) : (
        <>
        <form className="card" aria-label="Новая коллекция" onSubmit={(event) => void onCreate(event)}>
          <h2>Новая коллекция</h2>
          <label>
            Имя
            <input value={name} onChange={(event) => setName(event.target.value)} required />
          </label>
          <label>
            Расстояние
            <select
              value={distance}
              onChange={(event) =>
                setDistance(event.target.value as (typeof DISTANCES)[number]["value"])
              }
            >
              {DISTANCES.map((item) => (
                <option key={item.value} value={item.value}>
                  {item.label}
                </option>
              ))}
            </select>
          </label>
          <p>
            Размер вектора: <strong>{dimension ?? "…"}</strong>
          </p>
          <label>
            max_tokens
            <input
              type="number"
              min={1}
              value={maxTokens}
              onChange={(event) => setMaxTokens(Number(event.target.value))}
            />
          </label>
          <label>
            overlap
            <input
              type="number"
              min={0}
              value={overlap}
              onChange={(event) => setOverlap(Number(event.target.value))}
            />
          </label>
          <button type="submit" className="primary">
            Создать коллекцию
          </button>
        </form>

        <form className="card" aria-label="Обновление коллекции" onSubmit={(event) => event.preventDefault()}>
          <h2>Обновление коллекции</h2>
          <div className="collection-row">
            <label>
              Коллекция
              <select
                value={working ?? ""}
                onChange={(event) => void choose(event.target.value)}
                disabled={collections.length === 0}
              >
                {collections.length === 0 ? <option value="">Нет коллекций</option> : null}
                {collections.map((item) => (
                  <option key={item.name} value={item.name}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
            <button
              type="button"
              className="danger"
              disabled={!working}
              onClick={() => void onDeleteCollection()}
            >
              Удалить
            </button>
          </div>
          <label>
            Описание коллекции
            <textarea
              value={description}
              placeholder="Какие документы лежат в коллекции"
              disabled={!working}
              onChange={(event) => setDescription(event.target.value)}
            />
          </label>
          <label>
            Файлы .txt, .md или .json
            <input
              type="file"
              multiple
              accept=".txt,.md,.json"
              disabled={!working}
              onChange={(event) => {
                const picked = Array.from(event.target.files ?? [])
                event.target.value = ""
                addFiles(picked)
              }}
            />
          </label>
          <ul className="doc-window" aria-label="Документы">
            {documents.length === 0 && pending.length === 0 ? (
              <li className="empty">Документов пока нет.</li>
            ) : null}
            {documents.map((documentName) => (
              <li key={documentName} className={removed.includes(documentName) ? "removed" : undefined}>
                <span>{documentName}</span>
                <button type="button" aria-label={`Убрать ${documentName}`} onClick={() => toggleRemoved(documentName)}>
                  ×
                </button>
              </li>
            ))}
            {pending.map((file, index) => (
              <li key={`pending-${index}-${file.name}`}>
                <span>{file.name}</span>
                <button type="button" aria-label={`Убрать ${file.name}`} onClick={() => dropPending(file)}>
                  ×
                </button>
              </li>
            ))}
          </ul>
          <button type="button" className="primary" disabled={!working || !dirty} onClick={() => void onUpdate()}>
            Обновить коллекцию
          </button>
        </form>

        <form className="card" aria-label="Проверить поиск" onSubmit={(event) => void onSearch(event)}>
          <h2>Проверить поиск</h2>
          <label>
            Коллекция для поиска
            <select
              value={working ?? ""}
              onChange={(event) => void choose(event.target.value)}
              disabled={collections.length === 0}
            >
              {collections.length === 0 ? <option value="">Нет коллекций</option> : null}
              {collections.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name}
                </option>
              ))}
            </select>
          </label>
          <label>
            Запрос
            <input value={query} onChange={(event) => setQuery(event.target.value)} />
          </label>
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
          <button type="submit" className="primary" disabled={!working}>
            Искать
          </button>
          <ul className="hits" aria-label="Найденные документы">
            {hits.map((hit) => (
              <li key={hit.document_name}>
                <strong>{hit.document_name}</strong>
                <p>{hit.text}</p>
              </li>
            ))}
          </ul>
        </form>

        {error ? (
          <p className="alert" role="alert">
            {error}
          </p>
        ) : null}
        {notice ? <p className="notice">{notice}</p> : null}
        </>
      )}
    </div>
  )
}

function message(reason: unknown): string {
  return reason instanceof Error ? reason.message : "Запрос не выполнен."
}
