import { render, screen, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, expect, it, vi } from "vitest"

import { FeatureScreen } from "./FeatureScreen"
import { features, type Feature } from "./features"

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      const body = url.includes("/agent/run")
        ? { text: "ответ агента", flags: [] }
        : url.includes("rag-collection")
          ? { name: null }
          : url.includes("/agent/prompt")
            ? { prompt: "<system><role>консультант</role></system>" }
            : []
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    }),
  )
})

function navButtons() {
  return within(screen.getByRole("navigation", { name: "Фичи" })).getAllByRole("button")
}

it("shows the agent settings page with RAG, TOOLS, and PROMPT", async () => {
  render(<FeatureScreen items={features} />)

  expect(screen.getByRole("heading", { name: "Настройка агента" })).toBeInTheDocument()
  expect(features.map((item) => item.id)).toEqual(["rag", "tools", "prompt", "generation", "run"])
  expect(features.map((item) => item.title)).toEqual([
    "Базы знаний",
    "TOOLS",
    "PROMPT",
    "Параметры генерации",
    "RUN",
  ])
  expect(navButtons().map((button) => button.textContent)).toEqual([
    "Базы знаний",
    "TOOLS",
    "PROMPT",
    "Параметры генерации",
    "RUN",
  ])
  expect(screen.queryByText(/чат/i)).not.toBeInTheDocument()
  expect(await screen.findByText("Документов пока нет.")).toBeInTheDocument()
})

it("returns from TOOLS to the RAG panel", async () => {
  const user = userEvent.setup()
  render(<FeatureScreen items={features} />)

  await user.click(screen.getByRole("button", { name: "TOOLS" }))
  expect(await screen.findByRole("button", { name: "Добавить инструмент" })).toBeInTheDocument()

  await user.click(screen.getByRole("button", { name: "Базы знаний" }))
  expect(await screen.findByText("Документов пока нет.")).toBeInTheDocument()
  expect(navButtons().map((button) => button.textContent)).toEqual([
    "Базы знаний",
    "TOOLS",
    "PROMPT",
    "Параметры генерации",
    "RUN",
  ])
})

it("returns from PROMPT to the tools panel", async () => {
  const user = userEvent.setup()
  render(<FeatureScreen items={features} />)

  await user.click(screen.getByRole("button", { name: "PROMPT" }))
  expect(await screen.findByRole("button", { name: "Подтвердить" })).toBeInTheDocument()

  await user.click(screen.getByRole("button", { name: "TOOLS" }))
  expect(await screen.findByRole("button", { name: "Добавить инструмент" })).toBeInTheDocument()
  expect(navButtons().map((button) => button.textContent)).toEqual([
    "Базы знаний",
    "TOOLS",
    "PROMPT",
    "Параметры генерации",
    "RUN",
  ])
})

it("returns from RUN to the prompt and keeps the transcript", async () => {
  const user = userEvent.setup()
  render(<FeatureScreen items={features} />)

  await user.click(screen.getByRole("button", { name: "RUN" }))
  expect(screen.getByRole("button", { name: "Отправить" })).toBeInTheDocument()

  await user.type(screen.getByLabelText("Сообщение"), "какой номер")
  await user.click(screen.getByRole("button", { name: "Отправить" }))
  expect(await screen.findByText("ответ агента")).toBeInTheDocument()

  await user.click(screen.getByRole("button", { name: "PROMPT" }))
  expect(await screen.findByRole("button", { name: "Подтвердить" })).toBeInTheDocument()
  expect(navButtons().map((button) => button.textContent)).toEqual([
    "Базы знаний",
    "TOOLS",
    "PROMPT",
    "Параметры генерации",
    "RUN",
  ])

  await user.click(screen.getByRole("button", { name: "Базы знаний" }))
  expect(await screen.findByText("Документов пока нет.")).toBeInTheDocument()

  await user.click(screen.getByRole("button", { name: "RUN" }))
  expect(screen.getByText("какой номер")).toBeInTheDocument()
  expect(screen.getByText("ответ агента")).toBeInTheDocument()
})

it("adds another feature without removing RAG", () => {
  function Draft() {
    return <p>Черновик заявки</p>
  }
  const extra: Feature = { id: "draft", title: "Черновик", Panel: Draft }

  render(<FeatureScreen items={[...features, extra]} />)

  expect(navButtons().map((button) => button.textContent)).toEqual([
    "Базы знаний",
    "TOOLS",
    "PROMPT",
    "Параметры генерации",
    "RUN",
    "Черновик",
  ])
})
