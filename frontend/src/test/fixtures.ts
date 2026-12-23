import type { Conversation, Message, UserProfile } from "../types/domain"

export const testUser: UserProfile = { userId: "anonymous", displayName: "Anonymous", email: "anonymous@example.com" }

export const testAssistantMessage: Message = {
  id: "assistant-1",
  role: "assistant",
  content: "A useful answer.",
  createdAt: "2026-01-01T12:00:00.000Z",
  resultBlocks: [{ id: "markdown", kind: "markdown", content: "**Answer**" }],
  sources: [],
}

export const testConversation: Conversation = {
  id: "conversation-1",
  title: "A test conversation",
  updatedAt: "Just now",
  messages: [testAssistantMessage],
  status: "completed",
}
