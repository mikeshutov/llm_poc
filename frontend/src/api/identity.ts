import { apiRequest } from "./client"
import type { components } from "./generated"

export const identityApi = {
  get: () => apiRequest<components["schemas"]["UserProfile"]>("/api/v1/me"),
  update: (body: components["schemas"]["UserProfileUpdate"]) =>
    apiRequest<components["schemas"]["UserProfile"]>("/api/v1/me", { method: "PATCH", body }),
}
