import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"

import type { PromptApi, PromptPair } from "./api"
import { PromptPanel } from "./PromptPanel"

const builtin = "<system><role>консультант</role></system>"
const voice = "телефонный промпт"

function client(saved?: PromptPair, overrides: Partial<PromptApi> = {}): PromptApi {
  let current = { chat: builtin, ivr: voice, ...saved }
  return {
    getPrompt: vi.fn(async () => current),
    confirmPrompt: vi.fn(async (chat: string, ivr: string) => {
      current = { chat: chat.trim(), ivr: ivr.trim() }
      return current
    }),
    improvePrompt: vi.fn(async () => ({ chat: "исправленный промпт", ivr: "исправленный голос" })),
    ...overrides,
  }
}

it("shows the loaded prompt, empty conditions, and confirm underneath", async () => {
  render(<PromptPanel api={client()} />)

  const prompt = await screen.findByLabelText("Системный промпт")
  const conditions = screen.getByLabelText("Улучшить промпт с помощью AI")
  const button = screen.getByRole("button", { name: "Подтвердить" })

  expect(prompt).toHaveValue(builtin)
  expect(conditions).toHaveValue("")
  expect(screen.queryByRole("button", { name: "Улучшить" })).not.toBeInTheDocument()
  expect(prompt.compareDocumentPosition(conditions) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect(conditions.compareDocumentPosition(button) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
})

it("saves an edit without conditions", async () => {
  const user = userEvent.setup()
  const api = client()
  const { unmount } = render(<PromptPanel api={api} />)
  const prompt = await screen.findByLabelText("Системный промпт")

  await user.clear(prompt)
  await user.type(prompt, "новая роль")
  await user.click(screen.getByRole("button", { name: "Подтвердить" }))

  expect(await screen.findByText("Промпт сохранён.")).toBeInTheDocument()
  expect(api.confirmPrompt).toHaveBeenCalledWith("новая роль", voice)
  expect(api.improvePrompt).not.toHaveBeenCalled()
  unmount()
  render(<PromptPanel api={api} />)
  expect(await screen.findByLabelText("Системный промпт")).toHaveValue("новая роль")
})

it("draws the improved prompt and leaves it unsaved", async () => {
  const user = userEvent.setup()
  const api = client()
  render(<PromptPanel api={api} />)

  await user.type(await screen.findByLabelText("Улучшить промпт с помощью AI"), "отель")
  const improve = screen.getByRole("button", { name: "Улучшить" })
  const field = improve.parentElement
  expect(field?.className).toBe("improve-field")
  expect(improve.compareDocumentPosition(screen.getByRole("button", { name: "Подтвердить" })) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()

  await user.click(improve)

  expect(await screen.findByLabelText("Системный промпт")).toHaveValue("исправленный промпт")
  expect(screen.getByLabelText("Улучшить промпт с помощью AI")).toHaveValue("отель")
  expect(api.improvePrompt).toHaveBeenCalledWith(builtin, voice, "отель")
  expect(api.confirmPrompt).not.toHaveBeenCalled()
  expect(screen.queryByText("Промпт сохранён.")).not.toBeInTheDocument()

  await user.click(screen.getByRole("button", { name: "ivr" }))
  expect(screen.getByLabelText("Системный промпт")).toHaveValue("исправленный голос")
})

it("keeps both fields when confirm fails", async () => {
  const user = userEvent.setup()
  const api = client(undefined, {
    improvePrompt: vi.fn(async () => {
      throw new Error("Шлюз генерации вернул ошибку.")
    }),
  })
  render(<PromptPanel api={api} />)

  await user.type(await screen.findByLabelText("Улучшить промпт с помощью AI"), "клиника")
  await user.click(screen.getByRole("button", { name: "Улучшить" }))

  expect(await screen.findByRole("alert")).toHaveTextContent("Шлюз генерации вернул ошибку.")
  expect(screen.getByLabelText("Системный промпт")).toHaveValue(builtin)
  expect(screen.getByLabelText("Улучшить промпт с помощью AI")).toHaveValue("клиника")
  expect(screen.queryByText("Промпт сохранён.")).not.toBeInTheDocument()
})

it("does not send a second confirm while the first is in flight", async () => {
  const user = userEvent.setup()
  let release: (pair: PromptPair) => void = () => {}
  const api = client(undefined, {
    improvePrompt: vi.fn(
      () =>
        new Promise<PromptPair>((resolve) => {
          release = resolve
        }),
    ),
  })
  render(<PromptPanel api={api} />)
  await screen.findByLabelText("Системный промпт")

  await user.type(screen.getByLabelText("Улучшить промпт с помощью AI"), "отель")
  await user.click(screen.getByRole("button", { name: "Улучшить" }))
  await user.click(screen.getByRole("button", { name: "Улучшить" }))

  expect(api.improvePrompt).toHaveBeenCalledTimes(1)
  release({ chat: "готово", ivr: "голос готов" })
  expect(await screen.findByLabelText("Системный промпт")).toHaveValue("готово")
})
