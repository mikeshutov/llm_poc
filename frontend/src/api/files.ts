import { apiBlob, apiRequest } from "./client"
import type { components } from "./generated"

export const fileApi = {
  list: () => apiRequest<components["schemas"]["Page_Asset_"]>("/api/v1/files"),
  upload: (file: File) => {
    const body = new FormData()
    body.append("file", file)
    return apiRequest<components["schemas"]["Asset"]>("/api/v1/files", { method: "POST", headers: {}, body })
  },
  remove: (id: string) => apiRequest<void>(`/api/v1/files/${id}`, { method: "DELETE" }),
  content: (id: string) => apiBlob(`/api/v1/files/${id}/content`),
}
