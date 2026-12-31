import type { MessageRole } from "../constants/message-roles"
import type { AttachmentStatus, FeedbackValue, ResultBlockKind } from "../constants/domain-values"

export type TonePreferences = {
  verbosity?: "concise" | "balanced" | "detailed"
  formality?: "casual" | "neutral" | "formal"
  directness?: "low" | "medium" | "high"
  humor?: "none" | "light" | "frequent"
  technicalDepth?: "low" | "medium" | "high"
}

export type UserProfile = {
  userId: string
  conversationCount?: number
  displayName: string
  firstName?: string
  lastName?: string
  email?: string
  tone?: TonePreferences
  defaultModelProvider?: string
  defaultModel?: string
}

export type Source = {
  sourceId: string
  title: string
  url?: string
  excerpt?: string
  imageUrl?: string
  metadata?: Record<string, unknown>
}

export type EvidenceCard = {
  id: string
  title: string
  description: string
  source: string
  url?: string
  imageUrl?: string
  kind?: "generic" | "meal" | "magic"
  details?: Record<string, unknown>
}

export type Evidence = {
  id: string
  source: string
  type: string
  summary: string
  data: Record<string, unknown>
  metadata: Record<string, unknown>
  supportedComponents?: string[]
}

export type ResultBlock = {
  id: string
  content?: string
  kind?: ResultBlockKind
  cards?: EvidenceCard[]
  rows?: Record<string, string>[]
  metadata?: Record<string, unknown>
  evidenceIds?: string[]
  evidence?: Evidence[]
}

export type Message = {
  id: string
  role: MessageRole
  content: string
  createdAt: string
  roundtripId?: string
  attachments?: { assetId?: string; name: string; type: string; status: AttachmentStatus }[]
  resultBlocks?: ResultBlock[]
  sources?: Source[]
  feedback?: FeedbackValue
  followUp?: string
  executionLogs?: Record<string, unknown>[]
  metadata?: {
    steering?: boolean
    provider?: string
    model?: string
    duration?: string
    inputTokens?: number
    cachedInputTokens?: number
    outputTokens?: number
    totalTokens?: number
    totalLatencyMs?: number
    estimatedCost?: string
  }
}

export type Conversation = {
  id: string
  title: string
  summary?: string
  createdAt?: string
  updatedAt: string
  messages: Message[]
  modelProvider?: string
  model?: string
  modelInherited?: boolean
  status?: ConversationStatus
}

export type ConversationStatus = "running" | "waiting_for_input" | "completed" | "failed"

export type Agent = {
  id: string
  name: string
  description: string
  enabled: boolean
}

export type Job = {
  id: string
  name: string
  schedule: string
  enabled: boolean
}
