const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8090").replace(/\/$/, "")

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
