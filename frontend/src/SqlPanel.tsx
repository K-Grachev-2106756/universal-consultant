import { useEffect, useState, type FormEvent } from "react"

import {
  sqlApi as defaultApi,
  type SqlApi,
  type SqlBase,
  type SqlPreviewTable,
  type SqlRow,
} from "./api"

const COLUMN_TYPES = ["TEXT", "INTEGER", "REAL", "BOOLEAN", "DATE"]

type SqlPanelProps = {
  api?: SqlApi
}

export function SqlPanel({ api = defaultApi }: SqlPanelProps) {
  const [bases, setBases] = useState<SqlBase[]>([])
  const [working, setWorking] = useState<string | null>(null)
  const [preview, setPreview] = useState<SqlPreviewTable[]>([])
  const [name, setName] = useState("")
  const [separator, setSeparator] = useState("")
  const [files, setFiles] = useState<File[]>([])
  const [fileKey, setFileKey] = useState(0)
  const [drafts, setDrafts] = useState<Record<string, { type: string; description: string }>>({})
  const [sqlText, setSqlText] = useState("")
  const [hits, setHits] = useState<SqlRow[]>([])
  const [queried, setQueried] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)

  const selected = bases.find((item) => item.name === working) ?? null

  useEffect(() => {
    void api
      .listBases()
      .then((next) => {
        setBases(next)
        setWorking((current) =>
          current && next.some((item) => item.name === current) ? current : (next[0]?.name ?? null),
        )
      })
      .catch((reason: unknown) => setError(message(reason)))
  }, [api])

  useEffect(() => {
    if (!working) {
      setPreview([])
      return
    }
    void api
      .preview(working)
      .then(setPreview)
      .catch((reason: unknown) => setError(message(reason)))
  }, [api, working])

  useEffect(() => {
    const next: Record<string, { type: string; description: string }> = {}
    for (const base of bases) {
      for (const table of base.tables) {
        for (const column of table.columns) {
          next[key(base.name, table.name, column.name)] = {
            type: column.type,
            description: column.description,
          }
        }
      }
    }
    setDrafts(next)
  }, [bases])

  function choose(next: string) {
    setWorking(next)
    setHits([])
    setQueried(false)
    setError(null)
    setNotice(null)
  }

  async function onCreate(event: FormEvent) {
    event.preventDefault()
    setError(null)
    setNotice(null)
    try {
      const created = await api.createBase(name.trim(), files, separator)
      setBases((current) => [...current.filter((item) => item.name !== created.name), created])
      setWorking(created.name)
      setHits([])
      setQueried(false)
      setName("")
      setSeparator("")
      setFiles([])
      setFileKey((value) => value + 1)
      setNotice("База создана.")
    } catch (reason) {
      setError(message(reason))
    }
  }

  async function remove() {
    if (!working) {
      return
    }
    setError(null)
    setNotice(null)
    try {
      await api.deleteBase(working)
      const next = bases.filter((item) => item.name !== working)
      setBases(next)
      setWorking(next[0]?.name ?? null)
      setHits([])
      setQueried(false)
      setNotice("База удалена.")
    } catch (reason) {
      setError(message(reason))
    }
  }

  async function save(base: string, table: string, column: string) {
    const draft = drafts[key(base, table, column)]
    if (!draft) {
      return
    }
    setError(null)
    setNotice(null)
    try {
      const updated = await api.saveColumn(base, table, column, draft.type, draft.description)
      setBases((current) => current.map((item) => (item.name === updated.name ? updated : item)))
      setNotice("Столбец сохранён.")
    } catch (reason) {
      setError(message(reason))
    }
  }

  async function onQuery(event: FormEvent) {
    event.preventDefault()
    if (!working) {
      return
    }
    setError(null)
    setNotice(null)
    setHits([])
    try {
      setHits(await api.query(working, sqlText))
      setQueried(true)
    } catch (reason) {
      setQueried(false)
      setError(message(reason))
    }
  }

  return (
    <>
      <form className="card" aria-label="Новая SQL-база" onSubmit={(event) => void onCreate(event)}>
        <h2>Новая SQL-база</h2>
        <label>
          Имя
          <input value={name} onChange={(event) => setName(event.target.value)} required />
        </label>
        <label>
          Файлы
          <input
            key={fileKey}
            type="file"
            multiple
            accept=".sqlite,.db,.sqlite3,.txt,.csv,.xlsx,.json"
            onChange={(event) => setFiles(Array.from(event.target.files ?? []))}
          />
        </label>
        <label>
          Разделитель
          <input value={separator} onChange={(event) => setSeparator(event.target.value)} />
        </label>
        <button type="submit" className="primary">
          Создать базу
        </button>
      </form>

      <form className="card" aria-label="База" onSubmit={(event) => event.preventDefault()}>
        <h2>База</h2>
        <div className="collection-row">
          <label>
            База
            <select
              value={working ?? ""}
              onChange={(event) => choose(event.target.value)}
              disabled={bases.length === 0}
            >
              {bases.length === 0 ? <option value="">Нет баз</option> : null}
              {bases.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name}
                </option>
              ))}
            </select>
          </label>
          <button type="button" className="danger" disabled={!working} onClick={() => void remove()}>
            Удалить
          </button>
        </div>
        {selected
          ? selected.tables.map((table) => {
              const rows = preview.find((item) => item.name === table.name)?.rows ?? []
              return (
                <div key={table.name}>
                  <h3>{table.name}</h3>
                  <ul className="doc-window" aria-label={`Строки ${table.name}`}>
                    {rows.length === 0 ? <li className="empty">Строк пока нет.</li> : null}
                    {rows.map((row, index) => (
                      <li key={index}>
                        <span>{line(row)}</span>
                      </li>
                    ))}
                  </ul>
                  <div className="column-list">
                    {table.columns.map((column) => {
                      const draft = drafts[key(selected.name, table.name, column.name)] ?? {
                        type: column.type,
                        description: column.description,
                      }
                      return (
                        <div key={column.name} className="column-line">
                          <label>
                            {`Тип ${column.name}`}
                            <select
                              value={draft.type}
                              onChange={(event) =>
                                setDrafts((current) => ({
                                  ...current,
                                  [key(selected.name, table.name, column.name)]: {
                                    ...draft,
                                    type: event.target.value,
                                  },
                                }))
                              }
                            >
                              {COLUMN_TYPES.map((item) => (
                                <option key={item} value={item}>
                                  {item}
                                </option>
                              ))}
                            </select>
                          </label>
                          <label>
                            {`Описание ${column.name}`}
                            <input
                              value={draft.description}
                              onChange={(event) =>
                                setDrafts((current) => ({
                                  ...current,
                                  [key(selected.name, table.name, column.name)]: {
                                    ...draft,
                                    description: event.target.value,
                                  },
                                }))
                              }
                            />
                          </label>
                          <button
                            type="button"
                            aria-label={`Сохранить ${column.name}`}
                            onClick={() => void save(selected.name, table.name, column.name)}
                          >
                            Сохранить
                          </button>
                        </div>
                      )
                    })}
                  </div>
                </div>
              )
            })
          : null}
      </form>

      <form className="card" aria-label="Проверить запрос" onSubmit={(event) => void onQuery(event)}>
        <h2>Проверить запрос</h2>
        <label>
          Запрос
          <textarea value={sqlText} onChange={(event) => setSqlText(event.target.value)} />
        </label>
        <button type="submit" className="primary" disabled={!working}>
          Выполнить
        </button>
        <ul className="hits" aria-label="Результат запроса">
          {queried && hits.length === 0 ? <li className="empty">Пусто.</li> : null}
          {hits.map((row, index) => (
            <li key={index}>{line(row)}</li>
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
  )
}

function key(base: string, table: string, column: string): string {
  return `${base}.${table}.${column}`
}

function line(row: SqlRow): string {
  return Object.entries(row)
    .map(([name, value]) => `${name}: ${value ?? ""}`)
    .join(", ")
}

function message(reason: unknown): string {
  return reason instanceof Error ? reason.message : "Запрос не выполнен."
}
