import { cleanup } from "@testing-library/react"
import { afterEach } from "vitest"

import { bindAgent } from "./api"
import "@testing-library/jest-dom/vitest"

afterEach(() => {
  cleanup()
  bindAgent(null)
})
