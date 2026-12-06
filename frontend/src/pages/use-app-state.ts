import { useCallback, useEffect, useState } from "react"
import { agentApi, authApi, conversationApi, fileApi, identityApi, setAccessToken, turnApi } from "../api"
import type { components } from "../api/generated"
import type { Agent, Conversation, Evidence, Job, Message, ResultBlock, UserProfile } from "../types/domain"

export type AppDialog = "profile" | "agents" | "jobs" | "model" | "new-user" | null

export const initialJobs: Job[] = []

function toUser(profile: components["schemas"]["UserProfile"]): UserProfile {
  return {
    userId: profile.user_id,
    displayName: profile.display_name ?? profile.user_id,
    firstName: profile.first_name ?? undefined,
    lastName: profile.last_name ?? undefined,
    tone: profile.tone
      ? {
          verbosity: profile.tone.verbosity ?? undefined,
          formality: profile.tone.formality ?? undefined,
          directness: profile.tone.directness ?? undefined,
          technicalDepth: profile.tone.technical_depth ?? undefined,
          humor: profile.tone.humor ?? undefined,
        }
      : undefined,
  }
}

function toMessage(message: components["schemas"]["Message"]): Message {
  const metadata = message.metadata as {
    model?: string
    usage?: {
      input_tokens?: number
      cached_input_tokens?: number
      output_tokens?: number
      total_tokens?: number
      total_latency_ms?: number
      computed_total_cost?: string
    }
  }
  const usage = metadata.usage
  const payload = message.payload ?? {}
  return {
    id: message.message_id,
    roundtripId: message.roundtrip_id ?? undefined,
    role: message.role === "user" ? "user" : "assistant",
    content: message.content,
    createdAt: message.created_at ?? new Date().toISOString(),
    metadata: usage
      ? {
          model: metadata.model,
          inputTokens: usage.input_tokens,
          cachedInputTokens: usage.cached_input_tokens,
          outputTokens: usage.output_tokens,
          totalTokens: usage.total_tokens,
          totalLatencyMs: usage.total_latency_ms,
          estimatedCost: usage.computed_total_cost,
        }
      : metadata.model
        ? { model: metadata.model }
        : undefined,
    resultBlocks: toResultBlocks(payload),
    sources: toSources(payload),
    followUp: typeof payload.next_question === "string" ? payload.next_question : undefined,
  }
}

function toResultBlocks(
  payload: Record<string, unknown>,
  fallbackBlocks: Record<string, unknown>[] = [],
): ResultBlock[] {
  const rawBlocks: Record<string, unknown>[] = Array.isArray(payload.result)
    ? payload.result.filter((value): value is Record<string, unknown> => Boolean(value && typeof value === "object"))
    : fallbackBlocks
  const evidenceById =
    payload.evidence_by_id && typeof payload.evidence_by_id === "object"
      ? (payload.evidence_by_id as Record<string, Record<string, unknown>>)
      : {}
  return rawBlocks.map((rawBlock, index) => {
    const evidenceIds = Array.isArray(rawBlock.evidence_ids)
      ? rawBlock.evidence_ids.filter((value): value is string => typeof value === "string")
      : []
    const evidence = evidenceIds
      .map((id): Evidence | null => {
        const item = evidenceById[id]
        if (!item) return null
        return {
          id,
          source: typeof item.source === "string" ? item.source : "",
          type: typeof item.type === "string" ? item.type : "",
          summary: typeof item.summary === "string" ? item.summary : "",
          data: item.data && typeof item.data === "object" ? (item.data as Record<string, unknown>) : {},
          metadata:
            item.metadata && typeof item.metadata === "object" ? (item.metadata as Record<string, unknown>) : {},
        }
      })
      .filter((item): item is Evidence => item !== null)
    return {
      id: `block-${index}`,
      content: typeof rawBlock.content === "string" ? rawBlock.content : undefined,
      kind: "markdown",
      evidenceIds,
      evidence,
      metadata: { payload },
    }
  })
}

function toSources(payload: Record<string, unknown>) {
  const evidenceById =
    payload.evidence_by_id && typeof payload.evidence_by_id === "object"
      ? (payload.evidence_by_id as Record<string, Record<string, unknown>>)
      : {}
  const usedIds = Array.isArray(payload.used_evidence_ids)
    ? payload.used_evidence_ids.filter((value): value is string => typeof value === "string")
    : Object.keys(evidenceById)
  return usedIds.flatMap((id) => {
    const item = evidenceById[id]
    if (!item) return []
    const data = item.data && typeof item.data === "object" ? (item.data as Record<string, unknown>) : {}
    const urls = Array.isArray(data.urls) ? data.urls : []
    const urlValue = urls.find((value) => typeof value === "string" || (value && typeof value === "object"))
    const url =
      typeof urlValue === "string"
        ? urlValue
        : urlValue && typeof urlValue === "object" && "url" in urlValue
          ? String(urlValue.url)
          : undefined
    return [
      {
        sourceId: id,
        title: typeof data.title === "string" ? data.title : typeof item.summary === "string" ? item.summary : id,
        url,
        excerpt: typeof item.summary === "string" ? item.summary : undefined,
      },
    ]
  })
}

function toConversation(conversation: components["schemas"]["Conversation"], messages: Message[] = []): Conversation {
  return {
    id: conversation.conversation_id,
    title: conversation.title ?? "New conversation",
    updatedAt: conversation.updated_at ?? conversation.created_at ?? new Date().toISOString(),
    messages,
  }
}

function toAgent(agent: components["schemas"]["Agent"]): Agent {
  return {
    id: agent.agent_id,
    name: agent.name,
    description: agent.description ?? "",
    enabled: agent.configuration?.is_active ?? true,
  }
}

async function waitForTurn(turnId: string) {
  let current = await turnApi.get(turnId)
  for (let attempt = 0; attempt < 30 && (current.status === "queued" || current.status === "running"); attempt += 1) {
    await new Promise((resolve) => setTimeout(resolve, 500))
    current = await turnApi.get(turnId)
  }
  return current
}

export function useAppState() {
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [activeId, setActiveId] = useState("")
  const [users, setUsers] = useState<UserProfile[]>([])
  const [selectedUserId, setSelectedUserId] = useState("")
  const [agents, setAgents] = useState<Agent[]>([])
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [dialog, setDialog] = useState<AppDialog>(null)
  const [modelConversationId, setModelConversationId] = useState<string | null>(null)

  const loadUser = useCallback(async (userId: string) => {
    const session = await authApi.createSession({ user_id: userId })
    setAccessToken(session.access_token)
    const [profile, conversationPage, availableAgents] = await Promise.all([
      identityApi.get(),
      conversationApi.list(),
      agentApi.list(),
    ])
    const loadedConversations = await Promise.all(
      conversationPage.items.map(async (conversation) => {
        const messages = await conversationApi.messages(conversation.conversation_id)
        return toConversation(conversation, messages.items.map(toMessage))
      }),
    )
    setUsers((current) => {
      const loadedUser = toUser(profile)
      return current.some((user) => user.userId === loadedUser.userId)
        ? current.map((user) => (user.userId === loadedUser.userId ? loadedUser : user))
        : [...current, loadedUser]
    })
    setSelectedUserId(userId)
    setAgents(availableAgents.map(toAgent))
    setConversations(loadedConversations)
    setActiveId(loadedConversations[0]?.id ?? "")
    return loadedConversations
  }, [])

  useEffect(() => {
    let cancelled = false
    authApi
      .profiles()
      .then(async (profiles) => {
        const userId = profiles[0]?.user_id ?? "dev-user"
        if (!cancelled) {
          setUsers(profiles.map(toUser))
          await loadUser(userId)
        }
      })
      .catch(() => {
        if (!cancelled) setUsers([])
      })
    return () => {
      cancelled = true
    }
  }, [loadUser])

  const activeConversation = conversations.find((conversation) => conversation.id === activeId) ?? {
    id: "",
    title: "New conversation",
    updatedAt: new Date().toISOString(),
    messages: [],
  }

  const createConversation = async () => {
    const created = await conversationApi.create({ title: "New conversation", metadata: {} })
    const conversation = toConversation(created)
    setConversations((current) => [conversation, ...current])
    setActiveId(conversation.id)
    setSidebarOpen(false)
  }

  const deleteConversation = async (id: string) => {
    await conversationApi.delete(id)
    setConversations((current) => {
      const remaining = current.filter((conversation) => conversation.id !== id)
      setActiveId(id === activeId ? (remaining[0]?.id ?? "") : activeId)
      return remaining
    })
  }

  const sendMessage = async (text: string, file?: File) => {
    if (!activeId || busy) return
    setBusy(true)
    const userMessage: Message = {
      id: `pending-${Date.now()}`,
      role: "user",
      content: text,
      createdAt: new Date().toISOString(),
      attachments: file ? [{ name: file.name, type: file.type, status: "uploading" }] : undefined,
    }
    setConversations((current) =>
      current.map((conversation) =>
        conversation.id === activeId
          ? { ...conversation, messages: [...conversation.messages, userMessage] }
          : conversation,
      ),
    )
    try {
      const asset = file ? await fileApi.upload(file) : undefined
      const turn = await turnApi.create(activeId, {
        query: text,
        asset_ids: asset ? [asset.asset_id] : [],
        metadata: {},
      })
      const completedTurn = turn.answer ? turn : await waitForTurn(turn.turn_id)
      if (completedTurn.answer) {
        const sources = await turnApi.sources(completedTurn.turn_id)
        setConversations((current) =>
          current.map((conversation) =>
            conversation.id === activeId
              ? {
                  ...conversation,
                  messages: [
                    ...conversation.messages,
                    {
                      id: completedTurn.turn_id,
                      role: "assistant",
                      content: completedTurn.answer ?? "",
                      createdAt: completedTurn.completed_at ?? new Date().toISOString(),
                      roundtripId: completedTurn.turn_id,
                      resultBlocks: toResultBlocks(completedTurn.payload ?? {}, completedTurn.result_blocks ?? []),
                      metadata: completedTurn.usage
                        ? {
                            model: completedTurn.model ?? undefined,
                            inputTokens: completedTurn.usage.input_tokens,
                            cachedInputTokens: completedTurn.usage.cached_input_tokens,
                            outputTokens: completedTurn.usage.output_tokens,
                            totalTokens: completedTurn.usage.total_tokens,
                            totalLatencyMs: completedTurn.usage.total_latency_ms,
                            estimatedCost: completedTurn.usage.computed_total_cost,
                          }
                        : completedTurn.model || completedTurn.duration_ms
                          ? {
                              model: completedTurn.model ?? undefined,
                              totalLatencyMs: completedTurn.duration_ms ?? undefined,
                            }
                          : undefined,
                      sources: sources.map((source) => ({
                        sourceId: source.source_id,
                        title: source.title ?? source.source_id,
                        url: source.url ?? undefined,
                        excerpt: source.excerpt ?? undefined,
                      })),
                    },
                  ],
                }
              : conversation,
          ),
        )
      } else if (completedTurn.status === "failed") {
        setConversations((current) =>
          current.map((conversation) =>
            conversation.id === activeId
              ? {
                  ...conversation,
                  messages: [
                    ...conversation.messages,
                    {
                      id: `${completedTurn.turn_id}-error`,
                      role: "assistant",
                      content: "The request could not be completed.",
                      createdAt: new Date().toISOString(),
                      roundtripId: completedTurn.turn_id,
                    },
                  ],
                }
              : conversation,
          ),
        )
      }
    } finally {
      setBusy(false)
    }
  }

  const replayMessage = async (turnId: string) => {
    if (busy) return
    setBusy(true)
    try {
      const replayTurn = await turnApi.replay(turnId)
      const replayConversation = await conversationApi.get(replayTurn.conversation_id)
      const replayMessages = await conversationApi.messages(replayTurn.conversation_id)
      const replay = toConversation(replayConversation, replayMessages.items.map(toMessage))
      setConversations((current) => [replay, ...current.filter((conversation) => conversation.id !== replay.id)])
      setActiveId(replay.id)

      await waitForTurn(replayTurn.turn_id)
      const completedMessages = await conversationApi.messages(replay.id)
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === replay.id
            ? { ...replay, messages: completedMessages.items.map(toMessage) }
            : conversation,
        ),
      )
    } finally {
      setBusy(false)
    }
  }

  const updateFeedback = async (messageId: string, value: "up" | "down") => {
    const message = activeConversation.messages.find((item) => item.id === messageId)
    if (message?.roundtripId) {
      await turnApi.saveFeedback(message.roundtripId, { rating: value === "up" ? 1 : -1 })
    }
    setConversations((current) =>
      current.map((conversation) => ({
        ...conversation,
        messages: conversation.messages.map((item) => (item.id === messageId ? { ...item, feedback: value } : item)),
      })),
    )
  }

  return {
    conversations,
    activeId,
    activeConversation,
    users,
    selectedUserId,
    agents,
    sidebarOpen,
    busy,
    dialog,
    modelConversationId,
    setActiveId,
    setUsers,
    setSelectedUserId: (userId: string) => void loadUser(userId),
    setSidebarOpen,
    setDialog,
    setModelConversationId,
    createConversation,
    deleteConversation,
    sendMessage,
    replayMessage,
    updateFeedback,
  }
}
