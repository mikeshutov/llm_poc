import { apiRequest } from "./client"
import type { components } from "./generated"

export const conversationApi = {
  list: (limit = 20, before?: string | null) =>
    apiRequest<components["schemas"]["Page_Conversation_"]>(
      `/api/v1/conversations?limit=${limit}${before ? `&before=${encodeURIComponent(before)}` : ""}`,
    ),
  create: (body: components["schemas"]["ConversationCreate"]) =>
    apiRequest<components["schemas"]["Conversation"]>("/api/v1/conversations", { method: "POST", body }),
  get: (id: string) => apiRequest<components["schemas"]["Conversation"]>(`/api/v1/conversations/${id}`),
  delete: (id: string) => apiRequest<void>(`/api/v1/conversations/${id}`, { method: "DELETE" }),
  messages: (id: string, limit = 10, before?: string | null) =>
    apiRequest<components["schemas"]["ConversationMessagesPage"]>(
      `/api/v1/conversations/${id}/messages?limit=${limit}${before ? `&before=${encodeURIComponent(before)}` : ""}`,
    ),
  modelConfig: (id: string) =>
    apiRequest<components["schemas"]["ModelConfig"]>(`/api/v1/conversations/${id}/model-config`),
  updateModelConfig: (id: string, body: components["schemas"]["ModelConfig"]) =>
    apiRequest<components["schemas"]["ModelConfig"]>(`/api/v1/conversations/${id}/model-config`, {
      method: "PUT",
      body,
    }),
}
