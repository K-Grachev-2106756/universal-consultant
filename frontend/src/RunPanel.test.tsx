import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"

import type { RunApi, RunResult } from "./api"
import { RunPanel } from "./RunPanel"

function client(result: RunResult = { text: "ответ агента", flags: [] }, overrides: Partial<RunApi> = {}): RunApi {
  return {
    run: vi.fn(async () => result),
    ...overrides,
  }
}

it("shows the agent id and copies it", async () => {
  const user = userEvent.setup()
  const writeText = vi.fn(async () => undefined)
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: { writeText },
  })
  render(<RunPanel api={client()} agentId="hotel-agent" />)

  expect(screen.getByText("hotel-agent")).toBeInTheDocument()
  await user.click(screen.getByRole("button", { name: "Скопировать" }))
  expect(writeText).toHaveBeenCalledWith("hotel-agent")
  expect(screen.getByRole("button", { name: "Скопировано" })).toBeInTheDocument()
})

it("sends a message and shows the reply", async () => {
  const user = userEvent.setup()
  const api = client()
  render(<RunPanel api={api} />)

  await user.type(screen.getByLabelText("Сообщение"), "какой номер")
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(await screen.findByText("какой номер")).toBeInTheDocument()
  expect(screen.getByText("ответ агента")).toBeInTheDocument()
  expect(screen.getByLabelText("Сообщение")).toHaveValue("")
  expect(api.run).toHaveBeenCalledWith([{ role: "user", text: "какой номер" }], "chat")
})

it("does not send a blank message", async () => {
  const user = userEvent.setup()
  const api = client()
  render(<RunPanel api={api} />)

  await user.type(screen.getByLabelText("Сообщение"), "   ")
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(api.run).not.toHaveBeenCalled()
  expect(screen.queryByRole("listitem")).not.toBeInTheDocument()
})

it("keeps the draft when the turn fails", async () => {
  const user = userEvent.setup()
  const api = client({ text: "", flags: [] }, {
    run: vi.fn(async () => {
      throw new Error("Шлюз генерации вернул ошибку.")
    }),
  })
  render(<RunPanel api={api} />)

  await user.type(screen.getByLabelText("Сообщение"), "привет")
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(await screen.findByRole("alert")).toHaveTextContent("Шлюз генерации вернул ошибку.")
  expect(screen.getByLabelText("Сообщение")).toHaveValue("привет")
  expect(screen.queryByRole("listitem")).not.toBeInTheDocument()
})

it("does not send a second turn while the first is in flight", async () => {
  const user = userEvent.setup()
  let release: (result: RunResult) => void = () => {}
  const api = client(undefined, {
    run: vi.fn(
      () =>
        new Promise<RunResult>((resolve) => {
          release = resolve
        }),
    ),
  })
  render(<RunPanel api={api} />)

  await user.type(screen.getByLabelText("Сообщение"), "привет")
  await user.click(screen.getByRole("button", { name: "Отправить" }))
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(api.run).toHaveBeenCalledTimes(1)
  release({ text: "ответ агента", flags: [] })
  expect(await screen.findByText("ответ агента")).toBeInTheDocument()
})

it("closes the chat when the dialog ends", async () => {
  const user = userEvent.setup()
  const api = client({ text: "", flags: ["ended"] })
  render(<RunPanel api={api} />)

  await user.type(screen.getByLabelText("Сообщение"), "пока")
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(await screen.findByText("диалог завершен")).toBeInTheDocument()
  expect(screen.getByText("пока")).toBeInTheDocument()
  expect(screen.getAllByRole("listitem")).toHaveLength(2)
  expect(screen.getByRole("button", { name: "Отправить" })).toBeDisabled()
  expect(screen.getByLabelText("Сообщение")).toBeDisabled()
})

it("starts a new dialog after the previous one ended", async () => {
  const user = userEvent.setup()
  const api = client({ text: "", flags: ["ended"] })
  render(<RunPanel api={api} />)

  await user.type(screen.getByLabelText("Сообщение"), "пока")
  await user.click(screen.getByRole("button", { name: "Отправить" }))
  expect(await screen.findByText("диалог завершен")).toBeInTheDocument()

  await user.click(screen.getByRole("button", { name: "Новый диалог" }))

  expect(screen.queryByRole("listitem")).not.toBeInTheDocument()
  expect(screen.getByLabelText("Сообщение")).toBeEnabled()
  expect(screen.getByRole("button", { name: "Отправить" })).toBeEnabled()

  await user.type(screen.getByLabelText("Сообщение"), "ещё раз")
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(api.run).toHaveBeenLastCalledWith([{ role: "user", text: "ещё раз" }], "chat")
})

it("shows a tool call and does not send it back", async () => {
  const user = userEvent.setup()
  const api = client({
    text: "свободны три номера",
    flags: [],
    calls: [
      {
        name: "query_table_5d7b151d",
        arguments: { sql: "SELECT room FROM availability" },
      },
    ],
  })
  render(<RunPanel api={api} />)

  await user.type(screen.getByLabelText("Сообщение"), "какие номера")
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(await screen.findByText(/query_table_5d7b151d/)).toBeInTheDocument()
  expect(screen.getByText(/SELECT room FROM availability/)).toBeInTheDocument()
  expect(screen.getByText("свободны три номера")).toBeInTheDocument()

  await user.type(screen.getByLabelText("Сообщение"), "а занятые")
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(api.run).toHaveBeenLastCalledWith(
    [
      { role: "user", text: "какие номера" },
      { role: "assistant", text: "свободны три номера" },
      { role: "user", text: "а занятые" },
    ],
    "chat",
  )
})

it("shows the operator handoff line", async () => {
  const user = userEvent.setup()
  const api = client({ text: "передаю", flags: ["operator"] })
  render(<RunPanel api={api} />)

  await user.type(screen.getByLabelText("Сообщение"), "забронируй")
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(await screen.findByText("инициирован перевод на оператора")).toBeInTheDocument()
  expect(screen.getByText("передаю")).toBeInTheDocument()
  expect(screen.getByRole("button", { name: "Отправить" })).toBeDisabled()
})
