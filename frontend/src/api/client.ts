// In development, use Vite's same-origin /api proxy to avoid browser CORS
// failures. Deployments can provide an explicit API origin through env.
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "")

export function resolveApiResourceUrl(value: string | undefined | null): string | undefined {
  if (!value) return undefined
  const trimmed = value.trim()
  if (!trimmed || /^(?:https?:|data:|blob:|mailto:|#)/i.test(trimmed)) return trimmed || undefined

  if (trimmed.startsWith("sandbox:")) {
    return resolveApiResourceUrl(trimmed.slice("sandbox:".length))
  }

  if (trimmed.startsWith("/api/")) {
    return `${API_BASE_URL}${trimmed}`
  }

  if (trimmed.startsWith("/app/static/files/")) {
    return `${API_BASE_URL}/api/files/${trimmed.slice("/app/static/files/".length)}`
  }

  return trimmed
}

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message)
    this.name = "ApiError"
  }
}

type RequestOptions = Omit<RequestInit, "body"> & {
  body?: unknown
}

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const isFormData = options.body instanceof FormData
  const accessToken = typeof window === "undefined" ? null : window.localStorage.getItem("llm-poc.access-token")
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: {
      ...(isFormData ? {} : { "Content-Type": "application/json" }),
      ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}),
      ...options.headers,
    },
    body:
      options.body === undefined || isFormData ? (options.body as BodyInit | undefined) : JSON.stringify(options.body),
  })

  if (!response.ok) {
    throw new ApiError(response.status, await readErrorMessage(response))
  }

  if (response.status === 204) {
    return undefined as T
  }

  return response.json() as Promise<T>
}

export async function apiStream(path: string, options: Omit<RequestInit, "body"> = {}): Promise<Response> {
  const accessToken = typeof window === "undefined" ? null : window.localStorage.getItem("llm-poc.access-token")
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: {
      ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}),
      ...options.headers,
    },
  })

  if (!response.ok) {
    throw new ApiError(response.status, await readErrorMessage(response))
  }

  return response
}

export async function apiBlob(path: string): Promise<Blob> {
  const accessToken = typeof window === "undefined" ? null : window.localStorage.getItem("llm-poc.access-token")
  const response = await fetch(`${API_BASE_URL}${path}`, {
    headers: accessToken ? { Authorization: `Bearer ${accessToken}` } : undefined,
  })
  if (!response.ok) {
    throw new ApiError(response.status, await readErrorMessage(response))
  }
  return response.blob()
}

export function setAccessToken(token: string | null) {
  if (typeof window === "undefined") return
  if (token) window.localStorage.setItem("llm-poc.access-token", token)
  else window.localStorage.removeItem("llm-poc.access-token")
}

async function readErrorMessage(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as { detail?: string; message?: string }
    return payload.detail ?? payload.message ?? response.statusText
  } catch {
    return response.statusText
  }
}
