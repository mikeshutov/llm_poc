import { useCallback, useEffect, useRef, useState } from "react"
import { MESSAGE_ROLE_ASSISTANT, MESSAGE_ROLE_USER } from "../constants/message-roles"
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
    defaultModelProvider: profile.default_model_provider ?? undefined,
    defaultModel: profile.default_model ?? undefined,
  }
}

function toMessage(message: components["schemas"]["Message"]): Message {
  const metadata = message.metadata as {
    provider?: string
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
    role: message.role === MESSAGE_ROLE_USER ? MESSAGE_ROLE_USER : MESSAGE_ROLE_ASSISTANT,
    content: message.content,
    createdAt: message.created_at ?? new Date().toISOString(),
    metadata: usage
      ? {
          provider: metadata.provider,
          model: metadata.model,
          inputTokens: usage.input_tokens,
          cachedInputTokens: usage.cached_input_tokens,
          outputTokens: usage.output_tokens,
          totalTokens: usage.total_tokens,
          totalLatencyMs: usage.total_latency_ms,
          estimatedCost: usage.computed_total_cost,
        }
      : metadata.model
        ? { provider: metadata.provider, model: metadata.model }
        : undefined,
    resultBlocks: toResultBlocks(payload),
    sources: toSources(payload),
    followUp: typeof payload.next_question === "string" ? payload.next_question : undefined,
  }
}

function toRoundtripMessages(roundtrip: components["schemas"]["RoundtripMessages"]): Message[] {
  return [roundtrip.user_request, roundtrip.assistant_response]
    .filter((message): message is components["schemas"]["Message"] => Boolean(message))
    .map(toMessage)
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

function toConversation(
  conversation: components["schemas"]["Conversation"],
  messages: Message[] = [],
  modelConfig?: components["schemas"]["ModelConfig"],
): Conversation {
  return {
    id: conversation.conversation_id,
    title: conversation.title ?? "New conversation",
    updatedAt: conversation.updated_at ?? conversation.created_at ?? new Date().toISOString(),
    messages,
    modelProvider: modelConfig?.provider ?? undefined,
    model: modelConfig?.model ?? undefined,
    modelInherited: modelConfig?.inherited,
  }
}

function isDefaultConversationTitle(title: string): boolean {
  return ["New conversation", "Unnamed", "Untitled"].includes(title.trim())
}

function mergeMessage(messages: Message[], message: Message): Message[] {
  const existingIndex = messages.findIndex((item) => item.id === message.id)
  if (existingIndex === -1) return [...messages, message]

  return messages.map((item) => (item.id === message.id ? message : item))
}

function mergeMessages(messages: Message[], incoming: Message[]): Message[] {
  return incoming.reduce(mergeMessage, messages)
}

type TurnSource = components["schemas"]["Source"]

function toAssistantMessage(turn: components["schemas"]["Turn"], sources: TurnSource[] = []): Message | undefined {
  if (!turn.answer) return undefined

  return {
    id: turn.turn_id,
    role: MESSAGE_ROLE_ASSISTANT,
    content: turn.answer,
    createdAt: turn.completed_at ?? new Date().toISOString(),
    roundtripId: turn.turn_id,
    resultBlocks: toResultBlocks(turn.payload ?? {}, turn.result_blocks ?? []),
    metadata: turn.usage
      ? {
          provider: turn.provider ?? undefined,
          model: turn.model ?? undefined,
          inputTokens: turn.usage.input_tokens,
          cachedInputTokens: turn.usage.cached_input_tokens,
          outputTokens: turn.usage.output_tokens,
          totalTokens: turn.usage.total_tokens,
          totalLatencyMs: turn.usage.total_latency_ms,
          estimatedCost: turn.usage.computed_total_cost,
        }
      : turn.model || turn.duration_ms
        ? {
            provider: turn.provider ?? undefined,
            model: turn.model ?? undefined,
            totalLatencyMs: turn.duration_ms ?? undefined,
          }
        : undefined,
    sources: sources.map((source) => ({
      sourceId: source.source_id,
      title: source.title ?? source.source_id,
      url: source.url ?? undefined,
      excerpt: source.excerpt ?? undefined,
    })),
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
  while (current.status === "queued" || current.status === "running") {
    await new Promise((resolve) => setTimeout(resolve, 500))
    current = await turnApi.get(turnId)
  }
  return current
}

async function waitForConversationTitle(conversationId: string): Promise<string | null> {
  for (let attempt = 0; attempt < 6; attempt += 1) {
    const conversation = await conversationApi.get(conversationId).catch(() => null)
    if (conversation?.title && !isDefaultConversationTitle(conversation.title)) {
      return conversation.title
    }
    if (attempt < 5) await new Promise((resolve) => setTimeout(resolve, 250))
  }
  return null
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
  const [loadingPrevious, setLoadingPrevious] = useState(false)
  const [loadingMoreConversations, setLoadingMoreConversations] = useState(false)
  const loadedConversationIds = useRef(new Set<string>())
  const loadingConversationIds = useRef(new Set<string>())
  const previousMessageCursors = useRef(new Map<string, string | null>())
  const loadingPreviousConversationIds = useRef(new Set<string>())
  const conversationCursor = useRef<string | null>(null)

  const loadConversationDetails = useCallback(async (conversationId: string) => {
    if (loadedConversationIds.current.has(conversationId) || loadingConversationIds.current.has(conversationId)) {
      return
    }

    loadingConversationIds.current.add(conversationId)
    try {
      const [messages, modelConfig] = await Promise.all([
        conversationApi.messages(conversationId),
        conversationApi.modelConfig(conversationId),
      ])
      previousMessageCursors.current.set(conversationId, messages.previous_cursor ?? null)
      loadedConversationIds.current.add(conversationId)
      setConversations((current) =>
        current.map((item) =>
          item.id === conversationId
            ? {
                ...item,
                messages: messages.items.flatMap(toRoundtripMessages),
                modelProvider: modelConfig.provider ?? undefined,
                model: modelConfig.model ?? undefined,
                modelInherited: modelConfig.inherited,
                title: isDefaultConversationTitle(item.title)
                  ? (messages.conversation.title ?? item.title)
                  : item.title,
              }
            : item,
        ),
      )
    } finally {
      loadingConversationIds.current.delete(conversationId)
    }
  }, [])

  const loadUser = useCallback(async (userId: string) => {
    const session = await authApi.createSession({ user_id: userId })
    setAccessToken(session.access_token)
    const [profile, conversationPage, availableAgents] = await Promise.all([
      identityApi.get(),
      conversationApi.list(),
      agentApi.list(),
    ])
    loadedConversationIds.current = new Set()
    loadingConversationIds.current.clear()
    previousMessageCursors.current.clear()
    loadingPreviousConversationIds.current.clear()
    conversationCursor.current = conversationPage.previous_cursor ?? null
    const loadedConversations = conversationPage.items.map((conversation) => toConversation(conversation))
    setUsers((current) => {
      const loadedUser = toUser(profile)
      return current.some((user) => user.userId === loadedUser.userId)
        ? current.map((user) => (user.userId === loadedUser.userId ? loadedUser : user))
        : [...current, loadedUser]
    })
    setSelectedUserId(userId)
    setAgents(availableAgents.map(toAgent))
    setConversations(loadedConversations)
    const firstConversationId = loadedConversations[0]?.id ?? ""
    setActiveId(firstConversationId)
    if (firstConversationId) {
      const [messages, modelConfig] = await Promise.all([
        conversationApi.messages(firstConversationId),
        conversationApi.modelConfig(firstConversationId),
      ])
      previousMessageCursors.current.set(firstConversationId, messages.previous_cursor ?? null)
      loadedConversationIds.current.add(firstConversationId)
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === firstConversationId
            ? {
                ...conversation,
                messages: messages.items.flatMap(toRoundtripMessages),
                modelProvider: modelConfig.provider ?? undefined,
                model: modelConfig.model ?? undefined,
                modelInherited: modelConfig.inherited,
                title: isDefaultConversationTitle(conversation.title)
                  ? (messages.conversation.title ?? conversation.title)
                  : conversation.title,
              }
            : conversation,
        ),
      )
    }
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

  const createConversation = async (): Promise<Conversation> => {
    const created = await conversationApi.create({ metadata: {} })
    const conversation = toConversation(created, [], await conversationApi.modelConfig(created.conversation_id))
    loadedConversationIds.current.add(conversation.id)
    previousMessageCursors.current.set(conversation.id, null)
    loadingConversationIds.current.delete(conversation.id)
    setConversations((current) => [conversation, ...current])
    setActiveId(conversation.id)
    setSidebarOpen(false)
    return conversation
  }

  const loadMoreConversations = useCallback(async () => {
    const before = conversationCursor.current
    if (!before || loadingMoreConversations) return

    setLoadingMoreConversations(true)
    try {
      const page = await conversationApi.list(20, before)
      conversationCursor.current = page.previous_cursor ?? null
      const incoming = page.items.map((conversation) => toConversation(conversation))
      setConversations((current) => {
        const existingIds = new Set(current.map((conversation) => conversation.id))
        return [...current, ...incoming.filter((conversation) => !existingIds.has(conversation.id))]
      })
    } finally {
      setLoadingMoreConversations(false)
    }
  }, [loadingMoreConversations])

  const deleteConversation = async (id: string) => {
    await conversationApi.delete(id)
    loadedConversationIds.current.delete(id)
    loadingConversationIds.current.delete(id)
    previousMessageCursors.current.delete(id)
    loadingPreviousConversationIds.current.delete(id)
    setConversations((current) => {
      const remaining = current.filter((conversation) => conversation.id !== id)
      setActiveId(id === activeId ? (remaining[0]?.id ?? "") : activeId)
      return remaining
    })
  }

  const sendMessage = async (text: string, file?: File) => {
    if (busy) return
    setBusy(true)
    const conversationId = activeId || (await createConversation()).id
    const userMessage: Message = {
      id: `pending-${Date.now()}`,
      role: MESSAGE_ROLE_USER,
      content: text,
      createdAt: new Date().toISOString(),
      attachments: file ? [{ name: file.name, type: file.type, status: "uploading" }] : undefined,
    }
    setConversations((current) =>
      current.map((conversation) =>
        conversation.id === conversationId
          ? { ...conversation, messages: [...conversation.messages, userMessage] }
          : conversation,
      ),
    )
    try {
      const asset = file ? await fileApi.upload(file) : undefined
      const turn = await turnApi.create(conversationId, {
        query: text,
        asset_ids: asset ? [asset.asset_id] : [],
        metadata: {},
      })
      const completedTurn = turn.answer ? turn : await waitForTurn(turn.turn_id)
      if (completedTurn.status === "completed") {
        const latestTitle = await waitForConversationTitle(conversationId)
        if (latestTitle) {
          setConversations((current) =>
            current.map((conversation) =>
              conversation.id === conversationId && isDefaultConversationTitle(conversation.title)
                ? { ...conversation, title: latestTitle }
                : conversation,
            ),
          )
        }
        const sources = await turnApi.sources(completedTurn.turn_id).catch(() => [])
        let assistantMessage = toAssistantMessage(completedTurn, sources)

        if (!assistantMessage) {
          const latestMessages = await conversationApi.messages(conversationId)
          assistantMessage = latestMessages.items
            .flatMap(toRoundtripMessages)
            .find((message) => message.role === MESSAGE_ROLE_ASSISTANT && message.roundtripId === completedTurn.turn_id)
          if (assistantMessage && sources.length) {
            assistantMessage = {
              ...assistantMessage,
              sources: sources.map((source) => ({
                sourceId: source.source_id,
                title: source.title ?? source.source_id,
                url: source.url ?? undefined,
                excerpt: source.excerpt ?? undefined,
              })),
            }
          }
        }

        if (assistantMessage) {
          setConversations((current) =>
            current.map((conversation) =>
              conversation.id === conversationId
                ? { ...conversation, messages: mergeMessage(conversation.messages, assistantMessage) }
                : conversation,
            ),
          )
        }
      } else if (completedTurn.status === "failed") {
        setConversations((current) =>
          current.map((conversation) =>
            conversation.id === conversationId
              ? {
                  ...conversation,
                  messages: [
                    ...conversation.messages,
                    {
                      id: `${completedTurn.turn_id}-error`,
                      role: MESSAGE_ROLE_ASSISTANT,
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

  const selectConversation = useCallback(
    (conversationId: string) => {
      setActiveId(conversationId)
      void loadConversationDetails(conversationId)
    },
    [loadConversationDetails],
  )

  const loadPreviousMessages = useCallback(async (conversationId: string) => {
    const before = previousMessageCursors.current.get(conversationId)
    if (!before || loadingPreviousConversationIds.current.has(conversationId)) return

    loadingPreviousConversationIds.current.add(conversationId)
    setLoadingPrevious(true)
    try {
      const page = await conversationApi.messages(conversationId, 10, before)
      previousMessageCursors.current.set(conversationId, page.previous_cursor ?? null)
      const olderMessages = page.items.flatMap(toRoundtripMessages)
      setConversations((current) =>
        current.map((conversation) => {
          if (conversation.id !== conversationId) return conversation
          const existingIds = new Set(conversation.messages.map((message) => message.id))
          return {
            ...conversation,
            title: isDefaultConversationTitle(conversation.title)
              ? (page.conversation.title ?? conversation.title)
              : conversation.title,
            messages: [...olderMessages.filter((message) => !existingIds.has(message.id)), ...conversation.messages],
          }
        }),
      )
    } finally {
      loadingPreviousConversationIds.current.delete(conversationId)
      setLoadingPrevious(false)
    }
  }, [])

  const replayMessage = async (turnId: string) => {
    if (busy) return
    setBusy(true)
    try {
      const replayResponse = await turnApi.replay(turnId)

      // Keep the UI usable while an already-running API process still returns
      // the legacy pending Turn response. The new contract returns ReplayState
      // and follows this branch with a separate turn submission below.
      if ("turn_id" in replayResponse) {
        const legacyTurn = replayResponse
        const replayConversation = await conversationApi.get(legacyTurn.conversation_id)
        const replayMessages = await conversationApi.messages(legacyTurn.conversation_id)
        const replay = toConversation(replayConversation, replayMessages.items.flatMap(toRoundtripMessages))
        setConversations((current) => [replay, ...current.filter((conversation) => conversation.id !== replay.id)])
        setActiveId(replay.id)

        const completedTurn = legacyTurn.answer ? legacyTurn : await waitForTurn(legacyTurn.turn_id)
        if (completedTurn.status === "completed") {
          const sources = await turnApi.sources(completedTurn.turn_id).catch(() => [])
          const assistantMessage = toAssistantMessage(completedTurn, sources)
          const latestMessages = await conversationApi.messages(replay.id).catch(() => undefined)
          const completedMessages = assistantMessage ? [assistantMessage] : []
          setConversations((current) =>
            current.map((conversation) =>
              conversation.id === replay.id
                ? {
                    ...conversation,
                    messages: mergeMessages(conversation.messages, [
                      ...completedMessages,
                      ...(latestMessages?.items.flatMap(toRoundtripMessages) ?? []),
                    ]),
                  }
                : conversation,
            ),
          )
        }
        return
      }

      const replayState = replayResponse
      const replay = toConversation(replayState.conversation, replayState.messages?.map(toMessage) ?? [])
      setConversations((current) => [replay, ...current.filter((conversation) => conversation.id !== replay.id)])
      setActiveId(replay.id)

      const userMessage: Message = {
        id: `pending-${Date.now()}`,
        role: MESSAGE_ROLE_USER,
        content: replayState.prompt,
        createdAt: new Date().toISOString(),
      }
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === replay.id
            ? { ...conversation, messages: [...conversation.messages, userMessage] }
            : conversation,
        ),
      )

      const replayTurn = await turnApi.create(replay.id, {
        query: replayState.prompt,
        asset_ids: [],
        metadata: { replay_of: turnId },
      })
      const completedTurn = replayTurn.answer ? replayTurn : await waitForTurn(replayTurn.turn_id)

      if (completedTurn.status === "completed") {
        const sources = await turnApi.sources(completedTurn.turn_id).catch(() => [])
        let assistantMessage = toAssistantMessage(completedTurn, sources)

        if (!assistantMessage) {
          const latestMessages = await conversationApi.messages(replay.id)
          assistantMessage = latestMessages.items
            .flatMap(toRoundtripMessages)
            .find((message) => message.role === MESSAGE_ROLE_ASSISTANT && message.roundtripId === completedTurn.turn_id)
        }

        if (assistantMessage) {
          const latestMessages = await conversationApi.messages(replay.id).catch(() => undefined)
          setConversations((current) =>
            current.map((conversation) =>
              conversation.id === replay.id
                ? {
                    ...conversation,
                    messages: mergeMessages(
                      mergeMessage(conversation.messages, assistantMessage),
                      latestMessages?.items.flatMap(toRoundtripMessages) ?? [],
                    ),
                  }
                : conversation,
            ),
          )
        }
      } else if (completedTurn.status === "failed") {
        setConversations((current) =>
          current.map((conversation) =>
            conversation.id === replay.id
              ? {
                  ...conversation,
                  messages: mergeMessage(conversation.messages, {
                    id: `${completedTurn.turn_id}-error`,
                    role: MESSAGE_ROLE_ASSISTANT,
                    content: "The replay could not be completed.",
                    createdAt: new Date().toISOString(),
                    roundtripId: completedTurn.turn_id,
                  }),
                }
              : conversation,
          ),
        )
      }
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

  const saveConversationModel = async (conversationId: string, config: components["schemas"]["ModelConfig"]) => {
    const saved = await conversationApi.updateModelConfig(conversationId, config)
    setConversations((current) =>
      current.map((conversation) =>
        conversation.id === conversationId
          ? {
              ...conversation,
              modelProvider: saved.provider ?? undefined,
              model: saved.model ?? undefined,
              modelInherited: saved.inherited,
            }
          : conversation,
      ),
    )
    return saved
  }

  const saveUserModel = async (provider: string | null, model: string | null) => {
    const profile = await identityApi.update({ default_model_provider: provider, default_model: model })
    const loadedUser = toUser(profile)
    setUsers((current) => current.map((user) => (user.userId === loadedUser.userId ? loadedUser : user)))
    const currentConversations = conversations
    const refreshedModels = await Promise.all(
      currentConversations.map(
        async (conversation) => [conversation.id, await conversationApi.modelConfig(conversation.id)] as const,
      ),
    )
    const modelByConversation = new Map(refreshedModels)
    setConversations((current) =>
      current.map((conversation) => {
        const config = modelByConversation.get(conversation.id)
        return config && conversation.modelInherited
          ? {
              ...conversation,
              modelProvider: config.provider ?? undefined,
              model: config.model ?? undefined,
              modelInherited: config.inherited,
            }
          : conversation
      }),
    )
    return loadedUser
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
    loadingPrevious,
    loadingMoreConversations,
    dialog,
    modelConversationId,
    setActiveId: selectConversation,
    setUsers,
    setSelectedUserId: (userId: string) => void loadUser(userId),
    setSidebarOpen,
    setDialog,
    setModelConversationId,
    createConversation,
    deleteConversation,
    sendMessage,
    replayMessage,
    loadPreviousMessages,
    loadMoreConversations,
    updateFeedback,
    saveConversationModel,
    saveUserModel,
  }
}
