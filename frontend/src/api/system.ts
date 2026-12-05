import { apiRequest } from "./client"

export const systemApi = { ready: () => apiRequest<Record<string, unknown>>("/api/v1/ready") }
