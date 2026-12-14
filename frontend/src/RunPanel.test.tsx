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

it("keeps the dialog open when a request is saved", async () => {
  const user = userEvent.setup()
  const api = client({ text: "заявка готова", flags: ["request"] })
  render(<RunPanel api={api} />)

  await user.type(screen.getByLabelText("Сообщение"), "Анна")
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(await screen.findByText("заявка создана")).toBeInTheDocument()
  expect(screen.getByText("заявка готова")).toBeInTheDocument()
  expect(screen.getByRole("button", { name: "Отправить" })).toBeEnabled()
  expect(screen.getByLabelText("Сообщение")).toBeEnabled()

  await user.type(screen.getByLabelText("Сообщение"), "спасибо")
  await user.click(screen.getByRole("button", { name: "Отправить" }))

  expect(api.run).toHaveBeenLastCalledWith(
    [
      { role: "user", text: "Анна" },
      { role: "assistant", text: "заявка готова" },
      { role: "user", text: "спасибо" },
    ],
    "chat",
  )
})

it("exports the system prompt, functions, calls and generation settings", async () => {
  const user = userEvent.setup()
  const files: string[] = []
  const nativeBlob = Blob
  vi.spyOn(globalThis, "Blob").mockImplementation(function (bits?: BlobPart[], options?: BlobPropertyBag) {
    files.push(String(bits?.[0] ?? ""))
    return new nativeBlob(bits, options)
  })
  URL.createObjectURL = () => "blob:dialog"
  URL.revokeObjectURL = () => undefined
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined)
  const api = client({
    text: "заявка готова",
    flags: ["request"],
    calls: [
      {
        name: "create_request_ab12",
        arguments: { full_name: "Анна" },
        result: { ok: true, request_id: "req1" },
      },
    ],
  })
  render(
    <RunPanel
      api={api}
      loadSnapshot={async () => ({
        prompt: { chat: "роль чата", ivr: "роль отеля" },
        tools: [
          {
            name: "create_request_ab12",
            description: "Сохраняет заявку",
            parameters: { type: "object" },
          },
        ],
        generation: { temperature: 0, max_tokens: 2000, reasoning_options: { mode: "" } },
      })}
    />,
  )

  expect(screen.getByRole("button", { name: "Экспорт диалога" })).toBeDisabled()
  await user.click(screen.getByRole("button", { name: "ivr" }))
  await user.type(screen.getByLabelText("Сообщение"), "Анна")
  await user.click(screen.getByRole("button", { name: "Отправить" }))
  expect(await screen.findByText("заявка готова")).toBeInTheDocument()

  await user.click(screen.getByRole("button", { name: "Экспорт диалога" }))

  expect(files).toHaveLength(1)
  expect(JSON.parse(files[0])).toEqual([
    {
      completionOptions: { stream: false, temperature: 0, maxTokens: "2000" },
      messages: [
        { role: "system", text: "роль отеля" },
        { role: "user", text: "Анна" },
        {
          role: "assistant",
          toolCallList: {
            toolCalls: [
              { functionCall: { name: "create_request_ab12", arguments: { full_name: "Анна" } } },
            ],
          },
        },
        {
          role: "user",
          toolResultList: {
            toolResults: [
              {
                functionResult: {
                  name: "create_request_ab12",
                  content: "{\"ok\":true,\"request_id\":\"req1\"}",
                },
              },
            ],
          },
        },
        { role: "assistant", text: "заявка готова" },
      ],
      tools: [
        {
          function: {
            name: "create_request_ab12",
            description: "Сохраняет заявку",
            parameters: { type: "object" },
          },
        },
      ],
    },
  ])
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
