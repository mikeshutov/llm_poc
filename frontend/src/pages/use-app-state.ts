import { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { useQueryClient, type InfiniteData } from "@tanstack/react-query"
import { MESSAGE_ROLE_ASSISTANT, MESSAGE_ROLE_USER } from "../constants/message-roles"
import {
  ATTACHMENT_STATUS,
  APP_DIALOG,
  DEFAULT_CONVERSATION_TITLE,
  FEEDBACK_VALUE,
  TERMINAL_TURN_STATUSES,
  TURN_STATUS,
  QUESTION_STATUS,
  type FeedbackValue,
} from "../constants/domain-values"
import { authApi, conversationApi, fileApi, identityApi, setAccessToken, turnApi } from "../api"
import type { Question, TurnEvent } from "../api/turns"
import type { components } from "../api/generated"
import {
  appQueryKeys,
  useAgentsQuery,
  useConversationMessagesQuery,
  useConversationModelQuery,
  useConversationsQuery,
  useFilesQuery,
  useProfileQuery,
  useTurnQuestionsQuery,
} from "../queries/app-queries"
import { toAgent, toAssistantMessage, toConversation, toMessage, toRoundtripMessages, toUser } from "../lib/api-mappers"
import type { Conversation, Job, Message, UserProfile } from "../types/domain"

export type AppDialog = (typeof APP_DIALOG)[keyof typeof APP_DIALOG] | null
export const initialJobs: Job[] = []
const SELECTED_USER_STORAGE_KEY = "llm-poc.selected-user-id"

type ConversationPage = components["schemas"]["Page_Conversation_"]
type MessagePage = components["schemas"]["ConversationMessagesPage"]

function flattenConversations(data: InfiniteData<ConversationPage, unknown> | undefined): Conversation[] {
  const seen = new Set<string>()
  return (data?.pages.flatMap((page) => page.items) ?? []).flatMap((item) => {
    if (seen.has(item.conversation_id)) return []
    seen.add(item.conversation_id)
    return [toConversation(item)]
  })
}

function flattenMessages(data: InfiniteData<MessagePage, unknown> | undefined): Message[] {
  const seen = new Set<string>()
  return (
    data?.pages
      .slice()
      .reverse()
      .flatMap((page) => page.items) ?? []
  ).flatMap((roundtrip) =>
    toRoundtripMessages(roundtrip).filter((message) => {
      if (seen.has(message.id)) return false
      seen.add(message.id)
      return true
    }),
  )
}

function mergeMessages(messages: Message[], incoming: Message[]): Message[] {
  const byId = new Map(messages.map((message) => [message.id, message]))
  incoming.forEach((message) => byId.set(message.id, message))
  return [...byId.values()]
}

export function useAppState() {
  const queryClient = useQueryClient()
  const [sessionUserId, setSessionUserId] = useState<string | null>(null)
  const [selectedUserId, setSelectedUserId] = useState("")
  const [users, setUsers] = useState<UserProfile[]>([])
  const [activeId, setActiveId] = useState("")
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [processingConversationIds, setProcessingConversationIds] = useState<Set<string>>(() => new Set())
  const [dialog, setDialog] = useState<AppDialog>(null)
  const [modelConversationId, setModelConversationId] = useState<string | null>(null)
  const [optimisticMessages, setOptimisticMessages] = useState<Record<string, Message[]>>({})
  const [feedback, setFeedback] = useState<Record<string, FeedbackValue>>({})
  const [progressStatus, setProgressStatus] = useState<string | undefined>()
  const [pendingQuestions, setPendingQuestions] = useState<Question[]>([])
  const [allowQuestions, setAllowQuestions] = useState(true)
  const processingConversationIdsRef = useRef<Set<string>>(new Set())
  const selectedStreamRef = useRef<{ conversationId: string; turnId: string; controller: AbortController } | null>(null)

  const setConversationProcessing = useCallback((conversationId: string, processing: boolean) => {
    const next = new Set(processingConversationIdsRef.current)
    if (processing) next.add(conversationId)
    else next.delete(conversationId)
    processingConversationIdsRef.current = next
    setProcessingConversationIds(next)
  }, [])

  useEffect(() => {
    let cancelled = false
    authApi
      .profiles()
      .then(async (profiles) => {
        if (cancelled) return
        setUsers(
          profiles.map((profile) => ({
            userId: profile.user_id,
            displayName: profile.display_name ?? profile.user_id,
          })),
        )
        const storedUserId = window.localStorage.getItem(SELECTED_USER_STORAGE_KEY)
        const userId =
          profiles.find((profile) => profile.user_id === storedUserId)?.user_id ?? profiles[0]?.user_id ?? "dev-user"
        const session = await authApi.createSession({ user_id: userId })
        if (cancelled) return
        setAccessToken(session.access_token)
        window.localStorage.setItem(SELECTED_USER_STORAGE_KEY, userId)
        setSelectedUserId(userId)
        setSessionUserId(userId)
      })
      .catch(() => {
        if (!cancelled) setUsers([])
      })
    return () => {
      cancelled = true
    }
  }, [])

  const profileQuery = useProfileQuery(sessionUserId)
  const agentsQuery = useAgentsQuery(Boolean(sessionUserId))
  const filesQuery = useFilesQuery(sessionUserId)
  const conversationsQuery = useConversationsQuery(sessionUserId)
  const conversations = useMemo(() => flattenConversations(conversationsQuery.data), [conversationsQuery.data])
  const resolvedActiveId = activeId || conversations[0]?.id || ""
  const activeSummary = conversations.find((conversation) => conversation.id === resolvedActiveId)
  const locallyProcessing = processingConversationIds.has(resolvedActiveId)
  const messageQuery = useConversationMessagesQuery(sessionUserId, resolvedActiveId)
  const latestRoundtrip = messageQuery.data?.pages[0]?.items.at(-1)
  const busy = locallyProcessing || activeSummary?.status === "running" || latestRoundtrip?.status === "pending"
  const waitingTurnId = latestRoundtrip?.status === TURN_STATUS.WAITING_FOR_INPUT ? latestRoundtrip.roundtrip_id : null
  const questionsQuery = useTurnQuestionsQuery(waitingTurnId)
  const modelQuery = useConversationModelQuery(sessionUserId, resolvedActiveId)
  const modelDialogQuery = useConversationModelQuery(sessionUserId, modelConversationId ?? "")

  const profile = profileQuery.data ? toUser(profileQuery.data) : undefined
  const visibleUsers = useMemo(
    () =>
      profile && !users.some((item) => item.userId === profile.userId)
        ? [...users, profile]
        : users.map((item) => (profile && item.userId === profile.userId ? profile : item)),
    [profile, users],
  )
  const serverMessages = useMemo(() => flattenMessages(messageQuery.data), [messageQuery.data])
  const persistedAssistantRoundtripIds = useMemo(
    () =>
      new Set(
        serverMessages
          .filter((message) => message.role === MESSAGE_ROLE_ASSISTANT)
          .map((message) => message.roundtripId)
          .filter((id): id is string => Boolean(id)),
      ),
    [serverMessages],
  )
  const visibleOptimisticMessages = (optimisticMessages[resolvedActiveId] ?? []).filter((message) => {
    if (!message.roundtripId) return true
    if (message.role === MESSAGE_ROLE_ASSISTANT) return !persistedAssistantRoundtripIds.has(message.roundtripId)
    return !serverMessages.some(
      (persistedMessage) =>
        persistedMessage.role === MESSAGE_ROLE_USER &&
        persistedMessage.roundtripId === message.roundtripId &&
        persistedMessage.content === message.content,
    )
  })
  const activeMessages = mergeMessages(serverMessages, visibleOptimisticMessages).map((message) => ({
    ...message,
    feedback: feedback[message.id] ?? message.feedback,
  }))
  const displayedQuestions = questionsQuery.data ?? pendingQuestions
  const activeConversation: Conversation = activeSummary
    ? {
        ...activeSummary,
        messages: activeMessages,
        modelProvider: modelQuery.data?.provider ?? activeSummary.modelProvider,
        model: modelQuery.data?.model ?? activeSummary.model,
        modelInherited: modelQuery.data?.inherited ?? activeSummary.modelInherited,
      }
    : {
        id: resolvedActiveId,
        title: DEFAULT_CONVERSATION_TITLE,
        updatedAt: new Date().toISOString(),
        messages: activeMessages,
        modelProvider: modelQuery.data?.provider ?? undefined,
        model: modelQuery.data?.model ?? undefined,
        modelInherited: modelQuery.data?.inherited,
        status: "completed",
      }

  const updateConversationStatus = useCallback(
    (conversationId: string, status: Conversation["status"]) => {
      queryClient.setQueryData<InfiniteData<ConversationPage, unknown>>(
        appQueryKeys.conversations(sessionUserId ?? ""),
        (old) => {
          if (!old) return old
          return {
            ...old,
            pages: old.pages.map((page) => ({
              ...page,
              items: page.items.map((conversation) =>
                conversation.conversation_id === conversationId ? { ...conversation, status } : conversation,
              ),
            })),
          }
        },
      )
    },
    [queryClient, sessionUserId],
  )

  const selectConversation = useCallback((conversationId: string) => {
    setActiveId(conversationId)
    setPendingQuestions([])
    setSidebarOpen(false)
  }, [])

  const prependConversation = (conversation: components["schemas"]["Conversation"]) => {
    queryClient.setQueryData<InfiniteData<ConversationPage, unknown>>(
      appQueryKeys.conversations(sessionUserId ?? ""),
      (old) => {
        if (!old) return old
        return {
          ...old,
          pages: old.pages.map((page, index) =>
            index === 0 ? { ...page, items: [conversation, ...page.items] } : page,
          ),
        }
      },
    )
  }

  const createConversation = async (): Promise<Conversation> => {
    const created = await conversationApi.create({ metadata: {} })
    prependConversation(created)
    await queryClient.invalidateQueries({ queryKey: appQueryKeys.conversations(sessionUserId ?? "") })
    queryClient.setQueryData(appQueryKeys.conversationMessages(sessionUserId ?? "", created.conversation_id), undefined)
    const conversation = toConversation(created)
    setActiveId(conversation.id)
    setSidebarOpen(false)
    return conversation
  }

  const waitForSelectedTurn = useCallback(
    async (turnId: string, signal?: AbortSignal) => {
      const streamedTurn = await turnApi.streamEvents(turnId, {
        signal,
        onEvent: (event: TurnEvent) => {
          setProgressStatus(event.message)
          const questions = event.status === TURN_STATUS.WAITING_FOR_INPUT ? (event.questions ?? []) : []
          setPendingQuestions(questions)
          queryClient.setQueryData(appQueryKeys.turnQuestions(event.turn_id), questions)
        },
      })
      if (!streamedTurn) {
        const persistedTurn = await turnApi.get(turnId)
        if (
          persistedTurn.status === TURN_STATUS.WAITING_FOR_INPUT ||
          TERMINAL_TURN_STATUSES.includes(persistedTurn.status as (typeof TERMINAL_TURN_STATUSES)[number])
        ) {
          return persistedTurn
        }
        throw new Error("The turn event stream ended before a terminal result was received")
      }
      if (streamedTurn?.status === TURN_STATUS.COMPLETED) {
        return queryClient.fetchQuery({
          queryKey: appQueryKeys.turn(turnId),
          queryFn: () => turnApi.get(turnId),
          staleTime: 0,
        })
      }
      return streamedTurn
    },
    [queryClient],
  )

  useEffect(() => {
    const pendingRoundtrip = latestRoundtrip
    if (!resolvedActiveId || !pendingRoundtrip || pendingRoundtrip.status !== "pending" || locallyProcessing) return
    if (
      selectedStreamRef.current?.conversationId === resolvedActiveId &&
      selectedStreamRef.current.turnId === pendingRoundtrip.roundtrip_id
    )
      return

    selectedStreamRef.current?.controller.abort()
    const controller = new AbortController()
    selectedStreamRef.current = {
      conversationId: resolvedActiveId,
      turnId: pendingRoundtrip.roundtrip_id,
      controller,
    }
    void waitForSelectedTurn(pendingRoundtrip.roundtrip_id, controller.signal)
      .then(async (turn) => {
        if (turn.status === TURN_STATUS.COMPLETED) {
          updateConversationStatus(resolvedActiveId, "completed")
          const sources = await turnApi.sources(turn.turn_id).catch(() => [])
          const assistant = toAssistantMessage(turn, sources)
          if (assistant) {
            setOptimisticMessages((current) => {
              const messages = current[resolvedActiveId] ?? []
              if (
                messages.some(
                  (message) => message.role === MESSAGE_ROLE_ASSISTANT && message.roundtripId === turn.turn_id,
                )
              ) {
                return current
              }
              return { ...current, [resolvedActiveId]: [...messages, assistant] }
            })
          }
          await Promise.all([
            queryClient.refetchQueries({
              queryKey: appQueryKeys.conversationMessages(sessionUserId ?? "", resolvedActiveId),
            }),
            queryClient.invalidateQueries({ queryKey: appQueryKeys.conversations(sessionUserId ?? "") }),
          ])
        }
      })
      .catch((error) => {
        if (!controller.signal.aborted) console.error("Selected conversation stream failed", error)
      })
      .finally(() => {
        if (selectedStreamRef.current?.controller === controller) selectedStreamRef.current = null
      })
    return () => {
      controller.abort()
      if (selectedStreamRef.current?.controller === controller) selectedStreamRef.current = null
    }
  }, [
    latestRoundtrip,
    locallyProcessing,
    queryClient,
    resolvedActiveId,
    sessionUserId,
    updateConversationStatus,
    waitForSelectedTurn,
  ])

  const sendMessage = async (text: string, file?: File, questionsAllowed = false) => {
    setProgressStatus(undefined)
    setPendingQuestions([])
    const conversationId = resolvedActiveId || (await createConversation()).id
    setConversationProcessing(conversationId, true)
    const userMessage: Message = {
      id: `pending-${Date.now()}`,
      role: MESSAGE_ROLE_USER,
      content: text,
      createdAt: new Date().toISOString(),
      metadata: busy ? { steering: true } : undefined,
      attachments: file ? [{ name: file.name, type: file.type, status: ATTACHMENT_STATUS.UPLOADING }] : undefined,
    }
    setOptimisticMessages((current) => ({
      ...current,
      [conversationId]: [...(current[conversationId] ?? []), userMessage],
    }))
    try {
      const asset = file ? await fileApi.upload(file) : undefined
      const turn = await turnApi.create(conversationId, {
        query: text,
        asset_ids: asset ? [asset.asset_id] : [],
        metadata: {},
        allow_questions: questionsAllowed,
      })
      updateConversationStatus(conversationId, "running")
      setOptimisticMessages((current) => ({
        ...current,
        [conversationId]: (current[conversationId] ?? []).map((message) =>
          message.id === userMessage.id ? { ...message, roundtripId: turn.turn_id } : message,
        ),
      }))
      const completedTurn = turn.answer ? turn : await waitForSelectedTurn(turn.turn_id)
      if (completedTurn.status === TURN_STATUS.COMPLETED) {
        updateConversationStatus(conversationId, "completed")
        const sources = await turnApi.sources(completedTurn.turn_id).catch(() => [])
        const assistant = toAssistantMessage(completedTurn, sources)
        if (assistant)
          setOptimisticMessages((current) => ({
            ...current,
            [conversationId]: [...(current[conversationId] ?? []), assistant],
          }))
        await Promise.all([
          queryClient.refetchQueries({
            queryKey: appQueryKeys.conversationMessages(sessionUserId ?? "", conversationId),
          }),
          queryClient.invalidateQueries({ queryKey: appQueryKeys.conversations(sessionUserId ?? "") }),
        ])
      } else if (completedTurn.status === TURN_STATUS.WAITING_FOR_INPUT) {
        updateConversationStatus(conversationId, "waiting_for_input")
        await queryClient.invalidateQueries({ queryKey: appQueryKeys.conversations(sessionUserId ?? "") })
      } else if (completedTurn.status === TURN_STATUS.FAILED) {
        updateConversationStatus(conversationId, "failed")
        await Promise.all([
          queryClient.refetchQueries({
            queryKey: appQueryKeys.conversationMessages(sessionUserId ?? "", conversationId),
          }),
          queryClient.invalidateQueries({ queryKey: appQueryKeys.conversations(sessionUserId ?? "") }),
        ])
      }
    } finally {
      setConversationProcessing(conversationId, false)
      setProgressStatus(undefined)
    }
  }

  const answerQuestion = async (questionId: string, answer: string) => {
    const answered = await turnApi.answerQuestion(questionId, answer)
    queryClient.setQueryData<Question[]>(appQueryKeys.turnQuestions(answered.turn_id), (current) =>
      current?.map((question) =>
        question.question_id === questionId ? { ...question, status: answered.status } : question,
      ),
    )
    setPendingQuestions((current) =>
      current.map((question) =>
        question.question_id === questionId ? { ...question, status: answered.status } : question,
      ),
    )
    const currentQuestions =
      queryClient.getQueryData<Question[]>(appQueryKeys.turnQuestions(answered.turn_id)) ?? pendingQuestions
    const remaining = currentQuestions.filter(
      (question) => question.question_id !== questionId && question.status === QUESTION_STATUS.PENDING,
    )
    if (remaining.length || !answered.continuation_started) return

    setPendingQuestions([])
    queryClient.setQueryData<Question[]>(appQueryKeys.turnQuestions(answered.turn_id), [])

    const conversationId = resolvedActiveId
    setConversationProcessing(conversationId, true)
    updateConversationStatus(conversationId, "running")
    setProgressStatus(undefined)
    try {
      const completedTurn = await waitForSelectedTurn(answered.turn_id)
      if (completedTurn.status === TURN_STATUS.COMPLETED) {
        updateConversationStatus(completedTurn.conversation_id, "completed")
        const sources = await turnApi.sources(completedTurn.turn_id).catch(() => [])
        const assistant = toAssistantMessage(completedTurn, sources)
        if (assistant) {
          setOptimisticMessages((current) => ({
            ...current,
            [completedTurn.conversation_id]: [...(current[completedTurn.conversation_id] ?? []), assistant],
          }))
        }
        await Promise.all([
          queryClient.refetchQueries({
            queryKey: appQueryKeys.conversationMessages(sessionUserId ?? "", completedTurn.conversation_id),
          }),
          queryClient.invalidateQueries({ queryKey: appQueryKeys.conversations(sessionUserId ?? "") }),
        ])
      } else if (completedTurn.status === TURN_STATUS.WAITING_FOR_INPUT) {
        updateConversationStatus(completedTurn.conversation_id, "waiting_for_input")
      } else if (completedTurn.status === TURN_STATUS.FAILED) {
        updateConversationStatus(completedTurn.conversation_id, "failed")
        await Promise.all([
          queryClient.refetchQueries({
            queryKey: appQueryKeys.conversationMessages(sessionUserId ?? "", completedTurn.conversation_id),
          }),
          queryClient.invalidateQueries({
            queryKey: appQueryKeys.conversations(sessionUserId ?? ""),
          }),
        ])
      }
    } finally {
      setConversationProcessing(conversationId, false)
      setProgressStatus(undefined)
    }
  }

  const deleteConversation = async (conversationId: string) => {
    const key = appQueryKeys.conversations(sessionUserId ?? "")
    const previous = queryClient.getQueryData<InfiniteData<ConversationPage, unknown>>(key)
    queryClient.setQueryData<InfiniteData<ConversationPage, unknown>>(key, (old) =>
      old
        ? {
            ...old,
            pages: old.pages.map((page) => ({
              ...page,
              items: page.items.filter((item) => item.conversation_id !== conversationId),
            })),
          }
        : old,
    )
    try {
      await conversationApi.delete(conversationId)
      if (resolvedActiveId === conversationId) setActiveId("")
      queryClient.removeQueries({ queryKey: appQueryKeys.conversationMessages(sessionUserId ?? "", conversationId) })
      queryClient.removeQueries({ queryKey: appQueryKeys.conversationModel(sessionUserId ?? "", conversationId) })
    } catch (error) {
      queryClient.setQueryData(key, previous)
      throw error
    }
  }

  const loadPreviousMessages = async (conversationId: string) => {
    if (conversationId === resolvedActiveId && messageQuery.hasNextPage && !messageQuery.isFetchingNextPage)
      await messageQuery.fetchNextPage()
  }

  const loadMoreConversations = async () => {
    if (conversationsQuery.hasNextPage && !conversationsQuery.isFetchingNextPage)
      await conversationsQuery.fetchNextPage()
  }

  const replayMessage = async (turnId: string) => {
    setProgressStatus(undefined)
    let replayConversationId = ""
    try {
      const replay = await turnApi.replay(turnId)
      if (!("conversation" in replay)) return
      const replayConversation = toConversation(replay.conversation, (replay.messages ?? []).map(toMessage))
      replayConversationId = replayConversation.id
      prependConversation(replay.conversation)
      setActiveId(replayConversation.id)
      if (processingConversationIdsRef.current.has(replayConversation.id)) return
      setConversationProcessing(replayConversation.id, true)
      const replayTurn = await turnApi.create(replayConversation.id, {
        query: replay.prompt,
        asset_ids: [],
        metadata: { replay_of: turnId },
      })
      const completedTurn = replayTurn.answer ? replayTurn : await waitForSelectedTurn(replayTurn.turn_id)
      if (completedTurn.status === TURN_STATUS.COMPLETED) {
        await Promise.all([
          queryClient.refetchQueries({
            queryKey: appQueryKeys.conversationMessages(sessionUserId ?? "", replayConversation.id),
          }),
          queryClient.invalidateQueries({ queryKey: appQueryKeys.conversations(sessionUserId ?? "") }),
        ])
      }
    } finally {
      if (replayConversationId) setConversationProcessing(replayConversationId, false)
      setProgressStatus(undefined)
    }
  }

  const updateFeedback = async (messageId: string, value: FeedbackValue) => {
    const message = activeMessages.find((item) => item.id === messageId)
    const previous = feedback[messageId]
    setFeedback((current) => ({ ...current, [messageId]: value }))
    try {
      if (message?.roundtripId)
        await turnApi.saveFeedback(message.roundtripId, { rating: value === FEEDBACK_VALUE.UP ? 1 : -1 })
    } catch (error) {
      setFeedback((current) => {
        const next = { ...current }
        if (previous) next[messageId] = previous
        else delete next[messageId]
        return next
      })
      throw error
    }
  }

  const saveConversationModel = async (conversationId: string, config: components["schemas"]["ModelConfig"]) => {
    const saved = await conversationApi.updateModelConfig(conversationId, config)
    queryClient.setQueryData(appQueryKeys.conversationModel(sessionUserId ?? "", conversationId), saved)
    return saved
  }

  const saveUserModel = async (provider: string | null, model: string | null) => {
    const profile = await identityApi.update({ default_model_provider: provider, default_model: model })
    const loadedUser = toUser(profile)
    setUsers((current) => current.map((user) => (user.userId === loadedUser.userId ? loadedUser : user)))
    queryClient.setQueryData(appQueryKeys.profile(sessionUserId ?? ""), profile)
    await queryClient.invalidateQueries({ queryKey: ["conversation-model"] })
  }

  const uploadUserFile = async (file: File) => {
    await fileApi.upload(file)
    await queryClient.invalidateQueries({ queryKey: appQueryKeys.files(sessionUserId ?? "") })
  }

  const deleteUserFile = async (assetId: string) => {
    await fileApi.remove(assetId)
    await queryClient.invalidateQueries({ queryKey: appQueryKeys.files(sessionUserId ?? "") })
  }

  return {
    conversations,
    conversationCount: profile?.conversationCount ?? 0,
    activeId: resolvedActiveId,
    activeConversation,
    activeModelConfig: modelQuery.data,
    modelDialogConfig: modelDialogQuery.data,
    users: visibleUsers,
    selectedUserId,
    agents: agentsQuery.data?.map(toAgent) ?? [],
    files: filesQuery.data?.items ?? [],
    sidebarOpen,
    busy,
    loadingPrevious: messageQuery.isFetchingNextPage,
    loadingMoreConversations: conversationsQuery.isFetchingNextPage,
    dialog,
    modelConversationId,
    setActiveId: selectConversation,
    setUsers,
    setSelectedUserId: async (userId: string) => {
      const session = await authApi.createSession({ user_id: userId })
      setAccessToken(session.access_token)
      window.localStorage.setItem(SELECTED_USER_STORAGE_KEY, userId)
      setSelectedUserId(userId)
      setSessionUserId(userId)
      setActiveId("")
    },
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
    uploadUserFile,
    deleteUserFile,
    progressStatus: progressStatus ?? (busy ? "Working on your request" : undefined),
    pendingQuestions: displayedQuestions,
    answerQuestion,
    allowQuestions,
    setAllowQuestions,
  }
}
