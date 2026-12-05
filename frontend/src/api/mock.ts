import type { Conversation, UserProfile } from "../types/domain"

const now = new Date().toISOString()

export const demoUser: UserProfile = { userId: "anonymous", displayName: "Anonymous" }

export const demoConversations: Conversation[] = [
  {
    id: "conversation-1",
    title: "Explore a new topic",
    updatedAt: "Today",
    messages: [
      {
        id: "message-1",
        role: "user",
        content: "Help me understand how to evaluate a new idea.",
        createdAt: now,
      },
      {
        id: "message-2",
        role: "assistant",
        content:
          "A useful way to evaluate a new idea is to start with the outcome you want, then test the assumptions that matter most. I can help break that into a practical plan.",
        createdAt: now,
        roundtripId: "turn-1",
        resultBlocks: [
          {
            id: "result-1",
            kind: "markdown",
            content:
              "Start by writing down the desired outcome, the constraints, and the evidence that would change your mind.",
          },
        ],
        sources: [
          {
            sourceId: "source-1",
            title: "Example reference",
            excerpt: "A source will appear here when the backend returns evidence.",
          },
        ],
        metadata: { model: "demo-model", duration: "1.2s" },
      },
    ],
  },
  { id: "conversation-2", title: "Compare different approaches", updatedAt: "Yesterday", messages: [] },
  { id: "conversation-3", title: "Summarize recent notes", updatedAt: "Yesterday", messages: [] },
]
