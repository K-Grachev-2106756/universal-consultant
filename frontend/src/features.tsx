import type { ComponentType } from "react"

import { PromptPanel } from "./PromptPanel"
import { RagPanel } from "./RagPanel"
import { RunPanel } from "./RunPanel"
import { ToolsPanel } from "./ToolsPanel"

export type Feature = {
  id: string
  title: string
  Panel: ComponentType
}

export const features: Feature[] = [
  { id: "rag", title: "Базы знаний", Panel: RagPanel },
  { id: "tools", title: "TOOLS", Panel: ToolsPanel },
  { id: "prompt", title: "PROMPT", Panel: PromptPanel },
  { id: "run", title: "RUN", Panel: RunPanel },
]
