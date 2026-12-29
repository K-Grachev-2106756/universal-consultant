import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"

import type { Collection, RagApi, SqlApi, SqlBase } from "./api"
import { RagPanel } from "./RagPanel"

const hotel: Collection = {
  name: "hotel",
  vector_size: 256,
  distance: "cosine",
  hnsw_m: 16,
  hnsw_ef_construct: 100,
  max_tokens: 512,
  overlap: 64,
  points_count: 2,
  description: "Номера и цены отеля",
}

function api(overrides: Partial<RagApi> = {}): RagApi {
  return {
    listCollections: vi.fn(async () => [hotel]),
    createCollection: vi.fn(async () => hotel),
    deleteCollection: vi.fn(async () => undefined),
    selectCollection: vi.fn(async () => undefined),
    selectedCollection: vi.fn(async () => "hotel"),
    embeddingDimension: vi.fn(async () => 256),
    listDocuments: vi.fn(async () => ["old.txt"]),
    upload: vi.fn(async () => undefined),
    deleteDocument: vi.fn(async () => undefined),
    updateDescription: vi.fn(async () => hotel),
    search: vi.fn(async () => []),
    ...overrides,
  }
}

it("shows three cards without HNSW or a later chunking save", async () => {
  render(<RagPanel api={api()} />)

  expect(await screen.findByRole("form", { name: "Новая коллекция" })).toBeInTheDocument()
  expect(screen.getByRole("form", { name: "Обновление коллекции" })).toBeInTheDocument()
  expect(screen.getByRole("form", { name: "Проверить поиск" })).toBeInTheDocument()
  expect(screen.getByLabelText("max_tokens")).toHaveValue(512)
  expect(screen.getByLabelText("overlap")).toHaveValue(64)
  expect(screen.getByText("256")).toBeInTheDocument()
  expect(screen.queryByRole("spinbutton", { name: "Размер вектора" })).not.toBeInTheDocument()
  expect(screen.queryByLabelText(/HNSW/)).not.toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Сохранить чанкование" })).not.toBeInTheDocument()
  expect(screen.queryByText("Новые параметры применятся к следующей загрузке.")).not.toBeInTheDocument()
  expect(screen.queryByRole("heading", { name: "Коллекции" })).not.toBeInTheDocument()
  expect(screen.queryByRole("button", { name: "Сделать коллекцией RAG" })).not.toBeInTheDocument()
  const update = screen.getByRole("form", { name: "Обновление коллекции" })
  expect(within(update).getByRole("button", { name: "Удалить" })).toBeEnabled()
})

it("keeps indexed and new files in one list and drops an unsent file locally", async () => {
  const client = api()
  render(<RagPanel api={client} />)
  const file = new File(["текст"], "rooms.txt", { type: "text/plain" })
  const update = await screen.findByRole("form", { name: "Обновление коллекции" })
  await within(update).findByText("old.txt")

  await userEvent.upload(within(update).getByLabelText("Файлы .txt, .md или .json"), file)

  const list = within(update).getByRole("list", { name: "Документы" })
  expect(within(list).getByText("old.txt")).toBeInTheDocument()
  expect(within(list).getByText("rooms.txt")).toBeInTheDocument()
  await userEvent.click(within(list).getByRole("button", { name: "Убрать rooms.txt" }))

  expect(within(list).queryByText("rooms.txt")).not.toBeInTheDocument()
  expect(client.upload).not.toHaveBeenCalled()
})

it("rejects two files with the same name before any upload", async () => {
  const client = api({ listDocuments: vi.fn(async () => []) })
  render(<RagPanel api={client} />)
  const update = await screen.findByRole("form", { name: "Обновление коллекции" })
  const input = within(update).getByLabelText("Файлы .txt, .md или .json")

  await userEvent.upload(input, new File(["a"], "rooms.txt", { type: "text/plain" }))
  await userEvent.upload(input, new File(["b"], "rooms.txt", { type: "text/plain" }))
  await userEvent.click(within(update).getByRole("button", { name: "Обновить коллекцию" }))

  expect(await screen.findByRole("alert")).toHaveTextContent("Файлы с одинаковым именем.")
  expect(client.upload).not.toHaveBeenCalled()
  expect(client.deleteDocument).not.toHaveBeenCalled()
})

it("uploads a new file before deleting a marked document", async () => {
  const order: string[] = []
  const client = api({
    upload: vi.fn(async () => {
      order.push("upload")
    }),
    deleteDocument: vi.fn(async () => {
      order.push("delete")
    }),
  })
  render(<RagPanel api={client} />)
  const update = await screen.findByRole("form", { name: "Обновление коллекции" })
  await within(update).findByText("old.txt")

  await userEvent.click(within(update).getByRole("button", { name: "Убрать old.txt" }))
  await userEvent.upload(
    within(update).getByLabelText("Файлы .txt, .md или .json"),
    new File(["текст"], "rooms.txt", { type: "text/plain" }),
  )
  await userEvent.click(within(update).getByRole("button", { name: "Обновить коллекцию" }))

  expect(order).toEqual(["upload", "delete"])
  expect(client.deleteDocument).toHaveBeenCalledWith("hotel", "old.txt")
})

it("does not delete marked documents when an upload fails", async () => {
  const client = api({
    upload: vi.fn(async () => {
      throw new Error("эмбеддинг отклонён")
    }),
  })
  render(<RagPanel api={client} />)
  const update = await screen.findByRole("form", { name: "Обновление коллекции" })
  await within(update).findByText("old.txt")

  await userEvent.click(within(update).getByRole("button", { name: "Убрать old.txt" }))
  await userEvent.upload(
    within(update).getByLabelText("Файлы .txt, .md или .json"),
    new File(["текст"], "rooms.txt", { type: "text/plain" }),
  )
  await userEvent.click(within(update).getByRole("button", { name: "Обновить коллекцию" }))

  expect(await screen.findByRole("alert")).toHaveTextContent("эмбеддинг отклонён")
  expect(screen.queryByText("Коллекция обновлена.")).not.toBeInTheDocument()
  expect(client.deleteDocument).not.toHaveBeenCalled()
})

it("searches with top_k 5 and shows the whole document", async () => {
  const client = api({
    search: vi.fn(async () => [{ document_name: "rooms.txt", text: "полный текст договора" }]),
  })
  render(<RagPanel api={client} />)
  const search = await screen.findByRole("form", { name: "Проверить поиск" })

  expect(within(search).getByLabelText("top_k")).toHaveValue(5)
  await userEvent.type(within(search).getByLabelText("Запрос"), "номер")
  await userEvent.click(within(search).getByRole("button", { name: "Искать" }))

  expect(client.search).toHaveBeenCalledWith("hotel", "номер", 5)
  expect(await within(search).findByText("полный текст договора")).toBeInTheDocument()
  expect(within(search).queryByText("кусок чанка")).not.toBeInTheDocument()
})

function sqlClient(overrides: Partial<SqlApi> = {}): SqlApi {
  return {
    listBases: vi.fn(async () => []),
    createBase: vi.fn(async () => createdBase),
    saveColumn: vi.fn(async () => savedBase),
    deleteBase: vi.fn(async () => undefined),
    preview: vi.fn(async () => [{ name: "rooms", rows: [{ price: 10 }] }]),
    query: vi.fn(async () => [{ price: 10 }]),
    saveExamples: vi.fn(async () => savedBase),
    generateExample: vi.fn(async () => "SELECT price FROM rooms"),
    ...overrides,
  }
}

const createdBase: SqlBase = {
  name: "prices",
  tables: [
    {
      name: "rooms",
      marked: false,
      columns: [{ name: "price", type: "INTEGER", description: "" }],
      examples: [],
    },
  ],
}

const savedBase: SqlBase = {
  name: "prices",
  tables: [
    {
      name: "rooms",
      marked: true,
      columns: [{ name: "price", type: "INTEGER", description: "цена" }],
      examples: [],
    },
  ],
}

it("hides the rag cards for sql and saves a column", async () => {
  const user = userEvent.setup()
  const sql = sqlClient()
  render(<RagPanel api={api()} sql={sql} />)
  await screen.findByRole("form", { name: "Новая коллекция" })

  await user.selectOptions(screen.getByLabelText("Тип базы"), "sql")

  expect(screen.queryByRole("form", { name: "Новая коллекция" })).not.toBeInTheDocument()
  expect(screen.queryByRole("form", { name: "Обновление коллекции" })).not.toBeInTheDocument()
  expect(screen.queryByRole("form", { name: "Проверить поиск" })).not.toBeInTheDocument()
  await user.type(screen.getByLabelText("Имя"), "prices")
  const file = new File(["name,price\nquiet,10\n"], "rooms.csv", { type: "text/csv" })
  await user.upload(screen.getByLabelText("Файлы"), file)
  await user.type(screen.getByLabelText("Разделитель"), ",")
  await user.click(screen.getByRole("button", { name: "Создать базу" }))

  expect(sql.createBase).toHaveBeenCalledWith("prices", [expect.any(File)], ",")
  expect(await screen.findByRole("heading", { name: "rooms" })).toBeInTheDocument()
  expect(screen.getByLabelText("Тип price")).toHaveValue("INTEGER")
  await user.type(screen.getByLabelText("Описание price"), "цена")
  await user.click(screen.getByRole("button", { name: "Сохранить price" }))

  expect(sql.saveColumn).toHaveBeenCalledWith("prices", "rooms", "price", "INTEGER", "цена")
  expect(await screen.findByText("Столбец сохранён.")).toBeInTheDocument()
})

it("keeps a sql import error on the panel", async () => {
  const user = userEvent.setup()
  const sql = sqlClient({
    createBase: vi.fn(async () => {
      throw new Error("База с таким именем уже есть.")
    }),
  })
  render(<RagPanel api={api()} sql={sql} />)
  await screen.findByRole("form", { name: "Новая коллекция" })
  await user.selectOptions(screen.getByLabelText("Тип базы"), "sql")
  await user.type(screen.getByLabelText("Имя"), "prices")
  const file = new File(["name\nquiet\n"], "rooms.csv", { type: "text/csv" })
  await user.upload(screen.getByLabelText("Файлы"), file)
  await user.click(screen.getByRole("button", { name: "Создать базу" }))

  expect(await screen.findByRole("alert")).toHaveTextContent("База с таким именем уже есть.")
  expect(screen.queryByText("База создана.")).not.toBeInTheDocument()
})

it("selects a sql base, shows its rows, deletes it, and runs a query", async () => {
  const user = userEvent.setup()
  const availability: SqlBase = {
    name: "availability",
    tables: [
      {
        name: "availability",
        marked: true,
        columns: [
          { name: "room", type: "TEXT", description: "номер" },
          { name: "date", type: "DATE", description: "дата" },
        ],
        examples: [],
      },
    ],
  }
  const hotels: SqlBase = {
    name: "hotels-availability",
    tables: [
      {
        name: "rooms",
        marked: false,
        columns: [{ name: "price", type: "INTEGER", description: "" }],
        examples: [],
      },
    ],
  }
  const sql = sqlClient({
    listBases: vi.fn(async () => [availability, hotels]),
    preview: vi.fn(async (base: string) =>
      base === "availability"
        ? [{ name: "availability", rows: [{ room: "делюкс", date: "2026-11-16" }] }]
        : [{ name: "rooms", rows: [{ price: 10 }, { price: 20 }] }],
    ),
    query: vi.fn(async () => [{ price: 99 }]),
  })
  render(<RagPanel api={api()} sql={sql} />)
  await screen.findByRole("form", { name: "Новая коллекция" })
  await user.selectOptions(screen.getByLabelText("Тип базы"), "sql")

  expect(await screen.findByText("room: делюкс, date: 2026-11-16")).toBeInTheDocument()
  const editor = screen.getByRole("form", { name: "База" })
  await user.selectOptions(within(editor).getByLabelText("База"), "hotels-availability")
  expect(await screen.findByText("price: 10")).toBeInTheDocument()
  expect(screen.getByText("price: 20")).toBeInTheDocument()

  await user.type(screen.getByLabelText("Запрос"), "SELECT price FROM rooms")
  await user.click(screen.getByRole("button", { name: "Выполнить" }))
  expect(sql.query).toHaveBeenCalledWith("hotels-availability", "SELECT price FROM rooms")
  expect(await screen.findByText("price: 99")).toBeInTheDocument()

  await user.click(screen.getByRole("button", { name: "Удалить" }))
  expect(sql.deleteBase).toHaveBeenCalledWith("hotels-availability")
  expect(await screen.findByText("База удалена.")).toBeInTheDocument()
  expect(screen.queryByRole("option", { name: "hotels-availability" })).not.toBeInTheDocument()
  expect(within(editor).getByLabelText("База")).toHaveValue("availability")
})
