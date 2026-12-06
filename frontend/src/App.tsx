import { useState } from "react"

import { AgentHome } from "./AgentHome"
import { bindAgent, type AgentSummary } from "./api"
import { FeatureScreen } from "./FeatureScreen"
import { features } from "./features"

export function App() {
  const [agent, setAgent] = useState<AgentSummary | null>(null)

  function open(next: AgentSummary) {
    bindAgent(next.id)
    setAgent(next)
  }

  function close() {
    bindAgent(null)
    setAgent(null)
  }

  if (!agent) {
    return <AgentHome onOpen={open} />
  }
  return (
    <FeatureScreen items={features} agentName={agent.name} agentId={agent.id} onBack={close} />
  )
}
