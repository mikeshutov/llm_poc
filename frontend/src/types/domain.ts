export type UserProfile = {
  userId: string
  displayName: string
  firstName?: string
  lastName?: string
  email?: string
}

export type Source = {
  sourceId: string
  title: string
  url?: string
  excerpt?: string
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
}

export type ResultBlock = {
  id: string
  content?: string
  kind?: "markdown" | "cards" | "table" | "structured"
  cards?: EvidenceCard[]
  rows?: Record<string, string>[]
  metadata?: Record<string, unknown>
}

export type Message = {
  id: string
  role: "user" | "assistant" | "thinking"
  content: string
  createdAt: string
  roundtripId?: string
  attachments?: { name: string; type: string; status: "ready" | "uploading" | "failed" }[]
  resultBlocks?: ResultBlock[]
  sources?: Source[]
  feedback?: "up" | "down"
  followUp?: string
  metadata?: { model?: string; duration?: string }
}

export type Conversation = {
  id: string
  title: string
  updatedAt: string
  messages: Message[]
}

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
