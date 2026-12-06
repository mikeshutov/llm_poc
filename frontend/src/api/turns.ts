import { apiRequest } from "./client"
import type { components } from "./generated"

export const turnApi = {
  create: (conversationId: string, body: components["schemas"]["TurnCreate"]) =>
    apiRequest<components["schemas"]["Turn"]>(`/api/v1/conversations/${conversationId}/turns`, {
      method: "POST",
      body,
    }),
  get: (turnId: string) => apiRequest<components["schemas"]["Turn"]>(`/api/v1/turns/${turnId}`),
  sources: (turnId: string) => apiRequest<components["schemas"]["Source"][]>(`/api/v1/turns/${turnId}/sources`),
  feedback: (turnId: string) =>
    apiRequest<components["schemas"]["Feedback"] | null>(`/api/v1/turns/${turnId}/feedback`),
  saveFeedback: (turnId: string, body: components["schemas"]["FeedbackCreate"]) =>
    apiRequest<components["schemas"]["Feedback"]>(`/api/v1/turns/${turnId}/feedback`, { method: "PUT", body }),
  replay: (turnId: string) =>
    apiRequest<components["schemas"]["ReplayState"] | components["schemas"]["Turn"]>(`/api/v1/turns/${turnId}/replay`, {
      method: "POST",
    }),
}
