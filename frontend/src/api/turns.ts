import { apiRequest, apiStream } from "./client"
import { TERMINAL_TURN_STATUSES, TURN_STATUS, type QuestionStatus, type TurnStatus } from "../constants/domain-values"
import type { components } from "./generated"

type Turn = components["schemas"]["Turn"]

export type TurnEvent = {
  turn_id: string
  sequence: number
  status: TurnStatus
  phase: string
  message: string
  created_at?: string
  turn?: Turn
  questions?: Question[]
}

export type Question = {
  question_id: string
  turn_id: string
  question: string
  choices?: string[] | null
  allow_other: boolean
  status: QuestionStatus
  continuation_started: boolean
}

type StreamTurnEventsOptions = {
  after?: number
  onEvent?: (event: TurnEvent) => void
  maxReconnects?: number
  signal?: AbortSignal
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
        signal: options.signal,
      })
      if (!response.body) return undefined

      const result = await consumeTurnEventStream(response, options.onEvent, (sequence) => {
        cursor = sequence
      })
      if (result.done) return result.turn
      reconnects += 1
      await new Promise((resolve) => setTimeout(resolve, reconnectDelay(reconnects)))
    } catch (error) {
      if (options.signal?.aborted) throw error
      reconnects += 1
      if (reconnects > (options.maxReconnects ?? 3)) throw error
      await new Promise((resolve) => setTimeout(resolve, reconnectDelay(reconnects)))
    }
  }
  return undefined
}

async function consumeTurnEventStream(
  response: Response,
  onEvent: ((event: TurnEvent) => void) | undefined,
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
      if (!data) continue
      const payload = JSON.parse(data) as TurnEvent
      onEvent?.(payload)
      if (payload.turn) latestTurn = payload.turn
      if (TERMINAL_TURN_STATUSES.includes(payload.status as (typeof TERMINAL_TURN_STATUSES)[number])) done = true
      if (payload.status === TURN_STATUS.WAITING_FOR_INPUT && (payload.questions?.length ?? 0) > 0) done = true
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
  questions: (turnId: string) => apiRequest<Question[]>(`/api/v1/turns/${turnId}/questions`),
  answerQuestion: (questionId: string, answer: string) =>
    apiRequest<Question>(`/api/v1/questions/${questionId}/answer`, {
      method: "POST",
      body: { answer },
    }),
  cancelQuestion: (questionId: string) =>
    apiRequest<Question>(`/api/v1/questions/${questionId}/cancel`, {
      method: "POST",
    }),
  feedback: (turnId: string) =>
    apiRequest<components["schemas"]["Feedback"] | null>(`/api/v1/turns/${turnId}/feedback`),
  saveFeedback: (turnId: string, body: components["schemas"]["FeedbackCreate"]) =>
    apiRequest<components["schemas"]["Feedback"]>(`/api/v1/turns/${turnId}/feedback`, { method: "PUT", body }),
  replay: (turnId: string) =>
    apiRequest<components["schemas"]["ReplayState"] | components["schemas"]["Turn"]>(`/api/v1/turns/${turnId}/replay`, {
      method: "POST",
    }),
}
