import { apiRequest } from "./client"
import type { components } from "./generated"

export const agentApi = {
  list: () => apiRequest<components["schemas"]["Agent"][]>("/api/v1/agents"),
  create: (body: components["schemas"]["AgentCreate"]) =>
    apiRequest<components["schemas"]["Agent"]>("/api/v1/agents", { method: "POST", body }),
  remove: (id: string) => apiRequest<void>(`/api/v1/agents/${id}`, { method: "DELETE" }),
}
