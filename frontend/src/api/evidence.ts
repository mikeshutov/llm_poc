import { apiRequest } from "./client"
import type { Evidence } from "../types/domain"

export const evidenceApi = {
  get: (ids: string[]) => {
    const params = new URLSearchParams()
    ids.forEach((id) => params.append("ids", id))
    return apiRequest<Evidence[]>(`/api/v1/evidence?${params.toString()}`)
  },
}
