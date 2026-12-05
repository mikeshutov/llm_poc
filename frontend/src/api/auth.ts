import { apiRequest } from "./client"
import type { components } from "./generated"

export const authApi = {
  profiles: () => apiRequest<components["schemas"]["DevProfile"][]>("/api/v1/dev/profiles"),
  createSession: (body: components["schemas"]["DevSessionRequest"]) =>
    apiRequest<components["schemas"]["DevSession"]>("/api/v1/dev/sessions", { method: "POST", body }),
}
