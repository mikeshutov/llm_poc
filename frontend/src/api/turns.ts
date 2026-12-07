import { apiRequest, apiStream } from "./client"
import type { components } from "./generated"

type Turn = components["schemas"]["Turn"]

async function streamTurnEvents(turnId: string): Promise<Turn | undefined> {
  const response = await apiStream(`/api/v1/turns/${turnId}/events`)
  if (!response.body) return undefined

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
      const data = event
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice("data:".length).trim())
        .join("\n")
      if (!data || data === "{}") {
        if (event.includes("event: done")) done = true
        continue
      }
      if (event.includes("event: turn")) latestTurn = JSON.parse(data) as Turn
    }
  }

  while (!done) {
    const { value, done: streamDone } = await reader.read()
    if (value) consume(decoder.decode(value, { stream: !streamDone }))
    if (streamDone) break
  }
  consume(decoder.decode())
  await reader.cancel()
  return latestTurn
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
