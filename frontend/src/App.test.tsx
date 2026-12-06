import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, expect, it, vi } from "vitest"

import { App } from "./App"

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const method = init?.method ?? "GET"
      if (url.endsWith("/agents") && method === "POST") {
        const body = JSON.parse(String(init?.body)) as { name: string }
        if (!body.name.trim()) {
          return json({ detail: "Укажите имя агента." }, 400)
        }
        return json({ id: "hotel", name: body.name.trim() })
      }
      if (url.endsWith("/agents/clinic") && method === "PUT") {
        const body = JSON.parse(String(init?.body)) as { name: string }
        return json({ id: "clinic", name: body.name.trim() })
      }
      if (url.endsWith("/agents")) {
        return json([{ id: "clinic", name: "Клиника" }])
      }
      if (url.includes("/agent/run")) {
        return json({ text: "ответ агента", flags: [] })
      }
      if (url.includes("rag-collection")) {
        return json({ name: null })
      }
      if (url.includes("/agent/prompt")) {
        return json({ prompt: "<system><role>консультант</role></system>" })
      }
      if (url.includes("embedding-dimension")) {
        return json({ dimension: 256 })
      }
      return json([])
    }),
  )
})

it("opens the agent list before the settings screen", async () => {
  render(<App />)

  expect(await screen.findByRole("heading", { name: "Агенты" })).toBeInTheDocument()
  expect(screen.getByRole("heading", { name: "Новый агент" })).toBeInTheDocument()
  expect(screen.getByRole("heading", { name: "Имеющиеся агенты" })).toBeInTheDocument()
  expect(screen.getByDisplayValue("Клиника")).toBeInTheDocument()
  expect(screen.getByText("clinic")).toBeInTheDocument()
  expect(screen.queryByRole("heading", { name: "Настройка агента" })).not.toBeInTheDocument()
})

it("creates an agent and returns to the list", async () => {
  const user = userEvent.setup()
  render(<App />)
  await screen.findByRole("heading", { name: "Агенты" })

  await user.type(screen.getByLabelText("Имя"), "  Отель  ")
  await user.click(screen.getByRole("button", { name: "Создать" }))

  expect(await screen.findByRole("heading", { name: "Настройка агента" })).toBeInTheDocument()
  expect(screen.getByText("Отель")).toBeInTheDocument()
  expect(fetch).toHaveBeenCalledWith(
    "/api/agents",
    expect.objectContaining({
      method: "POST",
      body: JSON.stringify({ name: "Отель" }),
    }),
  )

  await user.click(screen.getByRole("button", { name: "К списку агентов" }))

  expect(await screen.findByRole("heading", { name: "Агенты" })).toBeInTheDocument()
  expect(screen.queryByRole("heading", { name: "Настройка агента" })).not.toBeInTheDocument()
})

it("waits for the list before saying it is empty", async () => {
  let release: (response: Response) => void = () => {}
  vi.stubGlobal(
    "fetch",
    vi.fn(
      (input: RequestInfo | URL) =>
        new Promise<Response>((resolve) => {
          if (String(input).endsWith("/agents")) {
            release = resolve
          }
        }),
    ),
  )
  render(<App />)

  expect(screen.getByRole("heading", { name: "Имеющиеся агенты" })).toBeInTheDocument()
  expect(screen.queryByText("Агентов пока нет.")).not.toBeInTheDocument()

  release(json([]))

  expect(await screen.findByText("Агентов пока нет.")).toBeInTheDocument()
})

it("removes an agent from the list", async () => {
  const user = userEvent.setup()
  render(<App />)
  await screen.findByRole("button", { name: "Удалить Клиника" })

  await user.click(screen.getByRole("button", { name: "Удалить Клиника" }))

  expect(screen.queryByDisplayValue("Клиника")).not.toBeInTheDocument()
  expect(screen.getByText("Агентов пока нет.")).toBeInTheDocument()
  expect(fetch).toHaveBeenCalledWith(
    "/api/agents/clinic",
    expect.objectContaining({ method: "DELETE" }),
  )
})

it("does not create an agent from a blank name", async () => {
  const user = userEvent.setup()
  render(<App />)
  await screen.findByRole("heading", { name: "Агенты" })

  await user.click(screen.getByRole("button", { name: "Создать" }))

  expect(screen.getByRole("heading", { name: "Агенты" })).toBeInTheDocument()
  expect(fetch).not.toHaveBeenCalledWith("/api/agents", expect.objectContaining({ method: "POST" }))
})

it("edits an existing agent and sends later requests with its id", async () => {
  const user = userEvent.setup()
  render(<App />)
  await screen.findByRole("button", { name: "Редактировать Клиника" })

  await user.click(screen.getByRole("button", { name: "Редактировать Клиника" }))

  expect(await screen.findByRole("heading", { name: "Настройка агента" })).toBeInTheDocument()
  expect(screen.getByText("Клиника")).toBeInTheDocument()
  expect(fetch).toHaveBeenCalledWith(
    "/api/collections",
    expect.objectContaining({
      headers: expect.any(Headers),
    }),
  )
  const collectionCall = vi.mocked(fetch).mock.calls.find((call) => String(call[0]) === "/api/collections")
  const headers = new Headers(collectionCall?.[1]?.headers)
  expect(headers.get("X-Agent-Id")).toBe("clinic")
})

it("renames an agent and copies its id", async () => {
  const user = userEvent.setup()
  const writeText = vi.fn(async () => undefined)
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: { writeText },
  })
  render(<App />)

  const field = await screen.findByLabelText("Название Клиника")
  await user.clear(field)
  await user.type(field, "Гостиница")
  await user.click(screen.getByRole("button", { name: "Сохранить название" }))

  expect(fetch).toHaveBeenCalledWith(
    "/api/agents/clinic",
    expect.objectContaining({
      method: "PUT",
      body: JSON.stringify({ name: "Гостиница" }),
    }),
  )
  expect(screen.getByLabelText("Название Гостиница")).toHaveValue("Гостиница")

  await user.click(screen.getByRole("button", { name: "Скопировать" }))
  expect(writeText).toHaveBeenCalledWith("clinic")
  expect(screen.getByRole("button", { name: "Скопировано" })).toBeInTheDocument()

  await user.click(screen.getByRole("button", { name: "Редактировать Гостиница" }))
  await user.click(await screen.findByRole("button", { name: "RUN" }))
  expect(screen.getByText("clinic")).toBeInTheDocument()
  expect(screen.getByRole("button", { name: "Скопировать" })).toBeInTheDocument()
})

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  })
}
