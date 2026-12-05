import { useState } from "react"
import { demoConversations, demoUser } from "../api/mock"
import type { Agent, Conversation, Job, Message, UserProfile } from "../types/domain"

export type AppDialog = "profile" | "agents" | "jobs" | "model" | "new-user" | null

export const initialAgents: Agent[] = [
  {
    id: "agent-1",
    name: "General assistant",
    description: "A flexible assistant for everyday questions.",
    enabled: true,
  },
]
export const initialJobs: Job[] = [
  { id: "job-1", name: "Weekly summary", schedule: "Every Monday at 9:00 AM", enabled: false },
]

function buildUserMessage(text: string, file?: File): Message {
  return {
    id: `message-${Date.now()}`,
    role: "user",
    content: text,
    createdAt: new Date().toISOString(),
    attachments: file ? [{ name: file.name, type: file.type, status: "ready" }] : undefined,
  }
}

export function useAppState() {
  const [conversations, setConversations] = useState<Conversation[]>(demoConversations)
  const [activeId, setActiveId] = useState(demoConversations[0].id)
  const [users, setUsers] = useState<UserProfile[]>([demoUser])
  const [selectedUserId, setSelectedUserId] = useState(demoUser.userId)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [dialog, setDialog] = useState<AppDialog>(null)
  const [modelConversationId, setModelConversationId] = useState<string | null>(null)

  const activeConversation = conversations.find((conversation) => conversation.id === activeId) ?? conversations[0]

  const createConversation = () => {
    const conversation: Conversation = {
      id: `conversation-${Date.now()}`,
      title: "New conversation",
      updatedAt: "Just now",
      messages: [],
    }
    setConversations((current) => [conversation, ...current])
    setActiveId(conversation.id)
    setSidebarOpen(false)
  }

  const deleteConversation = (id: string) => {
    setConversations((current) => {
      const remaining = current.filter((conversation) => conversation.id !== id)
      if (!remaining.length) {
        const fallback: Conversation = {
          id: `conversation-${Date.now()}`,
          title: "New conversation",
          updatedAt: "Just now",
          messages: [],
        }
        setActiveId(fallback.id)
        return [fallback]
      }
      if (id === activeId) setActiveId(remaining[0].id)
      return remaining
    })
  }

  const appendMessage = (message: Message) =>
    setConversations((current) =>
      current.map((conversation) =>
        conversation.id === activeId
          ? {
              ...conversation,
              title: conversation.title === "New conversation" ? message.content.slice(0, 34) : conversation.title,
              updatedAt: "Just now",
              messages: [...conversation.messages, message],
            }
          : conversation,
      ),
    )

  const sendMessage = (text: string, file?: File) => {
    setBusy(true)
    appendMessage(buildUserMessage(text, file))
    appendMessage({
      id: `thinking-${Date.now()}`,
      role: "thinking",
      content: "Thinkingâ€¦",
      createdAt: new Date().toISOString(),
    })
    window.setTimeout(() => {
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === activeId
            ? {
                ...conversation,
                messages: [
                  ...conversation.messages.filter((message) => message.role !== "thinking"),
                  {
                    id: `message-${Date.now()}`,
                    role: "assistant",
                    content: `Iâ€™m ready to help with â€œ${text}â€. Once the FastAPI turn endpoint is connected, this response will include live agent progress and evidence.`,
                    createdAt: new Date().toISOString(),
                    roundtripId: `turn-${Date.now()}`,
                    sources: [],
                    resultBlocks: [
                      {
                        id: `result-${Date.now()}`,
                        kind: "markdown",
                        content:
                          "The React conversation surface is now wired for messages, files, sources, feedback, replay, and pending states.",
                      },
                    ],
                    metadata: { model: "demo-model", duration: "0.4s" },
                  },
                ],
              }
            : conversation,
        ),
      )
      setBusy(false)
    }, 650)
  }

  const updateFeedback = (messageId: string, value: "up" | "down") =>
    setConversations((current) =>
      current.map((conversation) => ({
        ...conversation,
        messages: conversation.messages.map((message) =>
          message.id === messageId ? { ...message, feedback: value } : message,
        ),
      })),
    )

  return {
    conversations,
    activeId,
    activeConversation,
    users,
    selectedUserId,
    sidebarOpen,
    busy,
    dialog,
    modelConversationId,
    setActiveId,
    setUsers,
    setSelectedUserId,
    setSidebarOpen,
    setDialog,
    setModelConversationId,
    createConversation,
    deleteConversation,
    sendMessage,
    updateFeedback,
  }
}
