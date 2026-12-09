export const DEFAULT_CONVERSATION_TITLE = "New conversation"

export const APP_DIALOG = {
  PROFILE: "profile",
  AGENTS: "agents",
  JOBS: "jobs",
  MODEL: "model",
  NEW_USER: "new-user",
  FILES: "files",
} as const

export const TURN_STATUS = {
  QUEUED: "queued",
  RUNNING: "running",
  WAITING_FOR_INPUT: "waiting_for_input",
  PAUSED: "paused",
  COMPLETED: "completed",
  FAILED: "failed",
  CANCELLED: "cancelled",
} as const

export type TurnStatus = (typeof TURN_STATUS)[keyof typeof TURN_STATUS]

export const TERMINAL_TURN_STATUSES = [
  TURN_STATUS.PAUSED,
  TURN_STATUS.COMPLETED,
  TURN_STATUS.FAILED,
  TURN_STATUS.CANCELLED,
] as const

export const QUESTION_STATUS = {
  PENDING: "pending",
  ANSWERED: "answered",
  PROCESSED: "processed",
  CANCELLED: "cancelled",
} as const

export type QuestionStatus = (typeof QUESTION_STATUS)[keyof typeof QUESTION_STATUS]

export const RESPONSE_MODE = {
  POLLING: "polling",
  SSE: "sse",
} as const

export type ResponseMode = (typeof RESPONSE_MODE)[keyof typeof RESPONSE_MODE]

export const FEEDBACK_VALUE = {
  UP: "up",
  DOWN: "down",
} as const

export type FeedbackValue = (typeof FEEDBACK_VALUE)[keyof typeof FEEDBACK_VALUE]

export const ATTACHMENT_STATUS = {
  READY: "ready",
  UPLOADING: "uploading",
  FAILED: "failed",
} as const

export type AttachmentStatus = (typeof ATTACHMENT_STATUS)[keyof typeof ATTACHMENT_STATUS]

export const RESULT_BLOCK_KIND = {
  MARKDOWN: "markdown",
  CARDS: "cards",
  TABLE: "table",
  STRUCTURED: "structured",
} as const

export type ResultBlockKind = (typeof RESULT_BLOCK_KIND)[keyof typeof RESULT_BLOCK_KIND]

export const EVIDENCE_TYPES = {
  INLINE: ["file", "asset_details", "asset_results", "weather"],
  MAGIC_CARD: ["card_results", "magic_card_results"],
  MEAL: ["meal_results", "meal"],
  RULING: ["rules", "rulings"],
} as const

export const EVIDENCE_SOURCES = {
  INLINE: ["generic_web_search", "wikipedia_search", "structured_facts_lookup"],
} as const
