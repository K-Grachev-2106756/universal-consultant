import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { expect, it, vi } from "vitest"

import type { GenerationApi, GenerationSettings } from "./api"
import { GenerationPanel } from "./GenerationPanel"

const defaults: GenerationSettings = {
  temperature: 0,
  max_tokens: 2000,
  reasoning_options: { mode: "" },
}

function client(saved: GenerationSettings = defaults): GenerationApi {
  let current = { ...saved, reasoning_options: { ...saved.reasoning_options } }
  return {
    getGeneration: vi.fn(async () => current),
    saveGeneration: vi.fn(async (settings: GenerationSettings) => {
      current = { ...settings, reasoning_options: { ...settings.reasoning_options } }
      return current
    }),
  }
}

it("shows the saved generation parameters", async () => {
  render(
    <GenerationPanel
      api={client({
        temperature: 0.2,
        max_tokens: 700,
        reasoning_options: { mode: "ENABLED_HIDDEN" },
      })}
    />,
  )

  expect(await screen.findByLabelText("temperature")).toHaveValue(0.2)
  expect(screen.getByLabelText("max_tokens")).toHaveValue(700)
  expect(screen.getByLabelText("reasoning_options.mode")).toHaveValue("ENABLED_HIDDEN")
  expect(screen.queryByLabelText("top_k")).not.toBeInTheDocument()
  expect(screen.queryByLabelText("top_p")).not.toBeInTheDocument()
  expect(screen.queryByLabelText("repetition_penalty")).not.toBeInTheDocument()
})

it("saves an edit", async () => {
  const user = userEvent.setup()
  const api = client()
  render(<GenerationPanel api={api} />)

  const temperature = await screen.findByLabelText("temperature")
  await user.clear(temperature)
  await user.type(temperature, "0.4")
  await user.selectOptions(screen.getByLabelText("reasoning_options.mode"), "DISABLED")
  await user.click(screen.getByRole("button", { name: "Сохранить" }))

  expect(await screen.findByText("Параметры сохранены.")).toBeInTheDocument()
  expect(api.saveGeneration).toHaveBeenCalledWith({
    temperature: 0.4,
    max_tokens: 2000,
    reasoning_options: { mode: "DISABLED" },
  })
})
