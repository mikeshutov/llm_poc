import { apiRequest, apiStream } from "./client"
import type { components } from "./generated"

type Turn = components["schemas"]["Turn"]

export type TurnStateEvent = {
  turn_id: string
  sequence: number
  status: "queued" | "running" | "waiting_for_input" | "paused" | "completed" | "failed" | "cancelled"
  phase: string
  message: string
  created_at?: string
}

type StreamTurnEventsOptions = {
  after?: number
  onState?: (event: TurnStateEvent) => void
  maxReconnects?: number
}

const reconnectDelay = (attempt: number) => Math.min(250 * 2 ** attempt, 2_000)

async function streamTurnEvents(turnId: string, options: StreamTurnEventsOptions = {}): Promise<Turn | undefined> {
  let cursor = options.after
  let reconnects = 0

  while (reconnects <= (options.maxReconnects ?? 3)) {
    try {
      const query = cursor === undefined ? "" : `?after=${encodeURIComponent(cursor)}`
      const response = await apiStream(`/api/v1/turns/${turnId}/events${query}`, {
        headers: cursor === undefined ? undefined : { "Last-Event-ID": String(cursor) },
      })
      if (!response.body) return undefined

      const result = await consumeTurnEventStream(response, options.onState, (sequence) => {
        cursor = sequence
      })
      if (result.done) return result.turn
      reconnects += 1
      await new Promise((resolve) => setTimeout(resolve, reconnectDelay(reconnects)))
    } catch (error) {
      reconnects += 1
      if (reconnects > (options.maxReconnects ?? 3)) throw error
      await new Promise((resolve) => setTimeout(resolve, reconnectDelay(reconnects)))
    }
  }
  return undefined
}

async function consumeTurnEventStream(
  response: Response,
  onState: ((event: TurnStateEvent) => void) | undefined,
  onSequence: (sequence: number) => void,
): Promise<{ done: boolean; turn?: Turn }> {
  if (!response.body) return { done: false }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  let latestTurn: Turn | undefined
  let done = false

  const consume = (chunk: string) => {
    buffer += chunk
    const events = buffer.split("\n\n")
    buffer = events.pop() ?? ""
    for (const event of events) {
      const eventName = event
        .split("\n")
        .find((line) => line.startsWith("event:"))
        ?.slice("event:".length)
        .trim()
      const id = event
        .split("\n")
        .find((line) => line.startsWith("id:"))
        ?.slice("id:".length)
        .trim()
      const data = event
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice("data:".length).trim())
        .join("\n")
      if (id !== undefined && Number.isInteger(Number(id))) onSequence(Number(id))
      if (eventName === "state" && data) onState?.(JSON.parse(data) as TurnStateEvent)
      if (eventName === "turn" && data) latestTurn = JSON.parse(data) as Turn
      if (eventName === "done") done = true
    }
  }

  try {
    while (!done) {
      const { value, done: streamDone } = await reader.read()
      if (value) consume(decoder.decode(value, { stream: !streamDone }))
      if (streamDone) break
    }
    consume(decoder.decode())
  } finally {
    await reader.cancel()
  }
  return { done, turn: latestTurn }
}

export const turnApi = {
  create: (conversationId: string, body: components["schemas"]["TurnCreate"]) =>
    apiRequest<components["schemas"]["Turn"]>(`/api/v1/conversations/${conversationId}/turns`, {
      method: "POST",
      body,
    }),
  get: (turnId: string) => apiRequest<components["schemas"]["Turn"]>(`/api/v1/turns/${turnId}`),
  streamEvents: streamTurnEvents,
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
