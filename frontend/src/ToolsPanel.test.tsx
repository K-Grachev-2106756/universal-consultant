import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"

import type { AgentTool, Collection, ToolsApi } from "./api"
import { ToolsPanel, type ToolKind } from "./ToolsPanel"

const hotel: Collection = {
  name: "hotel",
  vector_size: 256,
  distance: "cosine",
  hnsw_m: 16,
  hnsw_ef_construct: 100,
  max_tokens: 512,
  overlap: 64,
  points_count: 0,
  description: "",
}

function client(tools: AgentTool[] = [], overrides: Partial<ToolsApi> = {}): ToolsApi {
  return {
    listTools: vi.fn(async () => [...tools]),
    addTool: vi.fn(async (kind: string, collection?: string, table?: { base: string; table: string }) => {
      const tool = {
        id: kind,
        kind,
        collection: collection ?? null,
        sql_base: table?.base ?? null,
        table: table?.table ?? null,
      }
      tools.push(tool)
      return tool
    }),
    updateTool: vi.fn(async (id: string) => {
      const tool = tools.find((item) => item.id === id)
      if (!tool) {
        throw new Error("Инструмент не найден.")
      }
      return tool
    }),
    removeTool: vi.fn(async (id: string) => {
      const index = tools.findIndex((tool) => tool.id === id)
      if (index >= 0) {
        tools.splice(index, 1)
      }
    }),
    listCollections: vi.fn(async () => [hotel]),
    listTables: vi.fn(async () => []),
    previewDescription: vi.fn(async () => "Готовое описание."),
    improveDescription: vi.fn(async () => "Улучшенное описание."),
    listRequests: vi.fn(async () => []),
    generateSql: vi.fn(async () => "SELECT price FROM rooms"),
    ...overrides,
  }
}

it("adds a parameterless tool without a collection field", async () => {
  const user = userEvent.setup()
  const api = client()
  render(<ToolsPanel api={api} />)
  await screen.findByText("Инструментов пока нет.")

  await user.click(screen.getByRole("button", { name: "Добавить инструмент" }))
  await user.selectOptions(screen.getByLabelText("Вид"), "end_dialog")

  expect(api.addTool).not.toHaveBeenCalled()
  expect(screen.queryByLabelText("Коллекция")).not.toBeInTheDocument()
  expect(screen.getByText(/У вызова нет аргументов/)).toBeInTheDocument()
  expect(screen.queryByRole("region", { name: "Параметры" })).not.toBeInTheDocument()
  expect(screen.getByLabelText("Описание")).toBeInTheDocument()
  await user.click(screen.getByRole("button", { name: "Сохранить инструмент" }))

  expect(api.addTool).toHaveBeenCalledWith("end_dialog", undefined, undefined, {
    description: "",
    examples: [],
  })
  expect(await screen.findByText("Инструмент добавлен.")).toBeInTheDocument()
  expect(screen.getByText("Окончание диалога")).toBeInTheDocument()
})

it("sends the english function name when it is edited", async () => {
  const user = userEvent.setup()
  const api = client()
  render(<ToolsPanel api={api} />)
  await user.click(screen.getByRole("button", { name: "Добавить инструмент" }))
  await user.selectOptions(screen.getByLabelText("Вид"), "end_dialog")

  const name = screen.getByLabelText("Название для модели")
  expect(name).toHaveValue("end_dialog")
  await user.clear(name)
  await user.type(name, "finish_chat")
  await user.click(screen.getByRole("button", { name: "Сохранить инструмент" }))

  expect(api.addTool).toHaveBeenCalledWith("end_dialog", undefined, undefined, {
    description: "",
    name: "finish_chat",
    examples: [],
  })
})

it("keeps a search tool unsent until the collection is confirmed", async () => {
  const user = userEvent.setup()
  const api = client()
  render(<ToolsPanel api={api} />)
  await screen.findByText("Инструментов пока нет.")

  await user.click(screen.getByRole("button", { name: "Добавить инструмент" }))
  await user.selectOptions(screen.getByLabelText("Вид"), "knowledge_search")

  expect(api.addTool).not.toHaveBeenCalled()
  const block = screen.getByRole("region", { name: "Добавить инструмент" })
  expect(within(block).getByLabelText("Коллекция")).toBeInTheDocument()
  expect(within(block).getByLabelText("top_k")).toHaveValue(5)
  expect(within(block).getByText("user_query — строка. Текст запроса к базе знаний")).toBeInTheDocument()
  expect(screen.getByText("Инструментов пока нет.")).toBeInTheDocument()
  await within(block).findByRole("option", { name: "hotel" })

  await user.selectOptions(within(block).getByLabelText("Коллекция"), "hotel")
  await user.click(within(block).getByRole("button", { name: "Сохранить инструмент" }))

  expect(api.addTool).toHaveBeenCalledWith(
    "knowledge_search",
    "hotel",
    undefined,
    expect.objectContaining({ top_k: 5, collection: "hotel", examples: [] }),
  )
  expect(await screen.findByText("Поиск по базе знаний (RAG): hotel")).toBeInTheDocument()
})

it("shows an add error on the panel", async () => {
  const user = userEvent.setup()
  const api = client([], {
    addTool: vi.fn(async () => {
      throw new Error("Такой инструмент уже добавлен.")
    }),
  })
  render(<ToolsPanel api={api} />)
  await screen.findByText("Инструментов пока нет.")

  await user.click(screen.getByRole("button", { name: "Добавить инструмент" }))
  await user.selectOptions(screen.getByLabelText("Вид"), "call_operator")
  await user.click(screen.getByRole("button", { name: "Сохранить инструмент" }))

  expect(await screen.findByText("Такой инструмент уже добавлен.")).toBeInTheDocument()
  expect(screen.queryByText("Инструмент добавлен.")).not.toBeInTheDocument()
  expect(screen.getByText("Инструментов пока нет.")).toBeInTheDocument()
  expect(screen.queryByLabelText("Коллекция")).not.toBeInTheDocument()
})

it("removes one saved tool", async () => {
  const user = userEvent.setup()
  const saved: AgentTool[] = [
    { id: "end", kind: "end_dialog", collection: null },
    { id: "search", kind: "knowledge_search", collection: "hotel" },
  ]
  const api = client(saved)
  render(<ToolsPanel api={api} />)
  const row = (await screen.findByText("Окончание диалога")).closest("li")
  if (!row) {
    throw new Error("строка инструмента не найдена")
  }

  await user.click(within(row).getByRole("button", { name: "Удалить" }))

  expect(api.removeTool).toHaveBeenCalledWith("end")
  expect(await screen.findByText("Инструмент удалён.")).toBeInTheDocument()
  expect(screen.queryByText("Окончание диалога")).not.toBeInTheDocument()
  expect(screen.getByText("Поиск по базе знаний (RAG): hotel")).toBeInTheDocument()
})

it("renders a custom kind field in the add block", async () => {
  const user = userEvent.setup()
  const note: ToolKind = {
    id: "note",
    label: "Заметка",
    field: { label: "Комментарий", control: "text" },
  }
  render(<ToolsPanel api={client()} kinds={[note]} />)
  await screen.findByText("Инструментов пока нет.")

  await user.click(screen.getByRole("button", { name: "Добавить инструмент" }))
  await user.selectOptions(screen.getByLabelText("Вид"), "note")

  const block = screen.getByRole("region", { name: "Добавить инструмент" })
  expect(within(block).getByLabelText("Комментарий")).toBeInTheDocument()
  expect(within(block).getByRole("button", { name: "Добавить инструмент" })).toBeInTheDocument()
})

it("confirms a marked table and keeps sql tables out of search", async () => {
  const user = userEvent.setup()
  const api = client([], {
    listTables: vi.fn(async () => [{ base: "prices", table: "rooms" }]),
  })
  render(<ToolsPanel api={api} />)
  await screen.findByText("Инструментов пока нет.")

  await user.click(screen.getByRole("button", { name: "Добавить инструмент" }))
  await user.selectOptions(screen.getByLabelText("Вид"), "knowledge_search")

  const block = screen.getByRole("region", { name: "Добавить инструмент" })
  expect(within(block).getByRole("option", { name: "hotel" })).toBeInTheDocument()
  expect(within(block).queryByRole("option", { name: "prices.rooms" })).not.toBeInTheDocument()
  expect(api.addTool).not.toHaveBeenCalled()

  await user.selectOptions(screen.getByLabelText("Вид"), "text2sql")

  expect(within(block).queryByRole("option", { name: "hotel" })).not.toBeInTheDocument()
  expect(within(block).getByRole("option", { name: "prices.rooms" })).toBeInTheDocument()
  expect(api.addTool).not.toHaveBeenCalled()
  await user.click(within(block).getByRole("button", { name: "Сохранить инструмент" }))

  expect(api.addTool).toHaveBeenCalledWith(
    "text2sql",
    undefined,
    { base: "prices", table: "rooms" },
    expect.objectContaining({ sql_base: "prices", table: "rooms", examples: [] }),
  )
  expect(await screen.findByText("Поиск по базе данных (Text2SQL): prices.rooms")).toBeInTheDocument()
})

it("saves a knowledge-search example next to the call parameter", async () => {
  const user = userEvent.setup()
  const api = client()
  render(<ToolsPanel api={api} />)
  await screen.findByText("Инструментов пока нет.")

  await user.click(screen.getByRole("button", { name: "Добавить инструмент" }))
  await user.selectOptions(screen.getByLabelText("Вид"), "knowledge_search")
  await user.click(screen.getByRole("button", { name: "Добавить пример" }))
  await user.type(screen.getByLabelText("Вопрос 1"), "тихий номер")
  await user.type(screen.getByLabelText("user_query 1"), "тихий номер")
  await user.click(screen.getByRole("button", { name: "Сохранить инструмент" }))

  expect(api.addTool).toHaveBeenCalledWith(
    "knowledge_search",
    "hotel",
    undefined,
    expect.objectContaining({
      examples: [{ question: "тихий номер", arguments: { user_query: "тихий номер" } }],
    }),
  )
})

it("generates a text2sql example into the sql parameter", async () => {
  const user = userEvent.setup()
  const api = client([], { listTables: vi.fn(async () => [{ base: "prices", table: "rooms" }]) })
  render(<ToolsPanel api={api} />)
  await screen.findByText("Инструментов пока нет.")

  await user.click(screen.getByRole("button", { name: "Добавить инструмент" }))
  await user.selectOptions(screen.getByLabelText("Вид"), "text2sql")
  expect(screen.getByText("sql — строка. Один читающий SQL-запрос к этой таблице")).toBeInTheDocument()
  await user.click(screen.getByRole("button", { name: "Добавить пример" }))
  await user.type(screen.getByLabelText("Вопрос 1"), "сколько стоит тихий")
  await user.click(screen.getByRole("button", { name: "Сгенерировать 1" }))

  expect(api.generateSql).toHaveBeenCalledWith(
    "prices",
    "rooms",
    "сколько стоит тихий",
    expect.any(Array),
  )
  expect(await screen.findByDisplayValue("SELECT price FROM rooms")).toBe(
    screen.getByLabelText("sql 1"),
  )
})

it("moves request fields into the custom tool", async () => {
  const user = userEvent.setup()
  const api = client()
  render(<ToolsPanel api={api} />)
  await screen.findByText("Инструментов пока нет.")

  await user.click(screen.getByRole("button", { name: "Добавить инструмент" }))
  await user.selectOptions(screen.getByLabelText("Вид"), "create_request")
  expect(await screen.findByText("Полей пока нет.")).toBeInTheDocument()
  expect(screen.queryByRole("region", { name: "Заявки" })).not.toBeInTheDocument()
  await user.type(screen.getByLabelText("Ключ"), "full_name")
  await user.type(screen.getByLabelText("Подпись"), "ФИО")
  await user.click(screen.getByRole("button", { name: "Добавить поле" }))
  await user.click(screen.getByRole("button", { name: "Сохранить инструмент" }))

  expect(api.addTool).toHaveBeenCalledWith(
    "create_request",
    undefined,
    undefined,
    expect.objectContaining({
      fields: [
        expect.objectContaining({
          key: "full_name",
          label: "ФИО",
          type: "string",
          required: true,
        }),
      ],
    }),
  )
})

it("improves a tool description and keeps the manual edit", async () => {
  const user = userEvent.setup()
  const saved: AgentTool[] = [{ id: "end", kind: "end_dialog", collection: null, description: "своё" }]
  const api = client(saved)
  render(<ToolsPanel api={api} />)
  await user.click(await screen.findByRole("button", { name: "Настроить" }))

  const description = screen.getByLabelText("Описание")
  expect(description).toHaveValue("своё")
  expect(description).toHaveAttribute("readonly")
  expect(screen.queryByLabelText("Улучшить промпт с помощью AI")).not.toBeInTheDocument()
  await user.click(screen.getByRole("button", { name: "Редактировать" }))
  await user.clear(description)
  await user.type(description, "вручную")
  await user.type(screen.getByLabelText("Улучшить промпт с помощью AI"), "короче")
  await user.click(screen.getByRole("button", { name: "Улучшить" }))
  expect(api.improveDescription).toHaveBeenCalledWith("вручную", "короче")
  expect(await screen.findByDisplayValue("Улучшенное описание.")).toBe(description)

  await user.click(screen.getByRole("button", { name: "Сохранить инструмент" }))
  expect(api.updateTool).toHaveBeenCalledWith(
    "end",
    expect.objectContaining({ description: "Улучшенное описание." }),
  )
})
