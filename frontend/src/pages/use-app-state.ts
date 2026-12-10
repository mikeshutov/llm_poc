import { useCallback, useEffect, useMemo, useState } from "react"
import { useQueryClient, type InfiniteData } from "@tanstack/react-query"
import { MESSAGE_ROLE_ASSISTANT, MESSAGE_ROLE_USER } from "../constants/message-roles"
import {
  ATTACHMENT_STATUS,
  APP_DIALOG,
  DEFAULT_CONVERSATION_TITLE,
  FEEDBACK_VALUE,
  TURN_STATUS,
  RESPONSE_MODE,
  QUESTION_STATUS,
  type ResponseMode,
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

async function waitForTurn(turnId: string, queryClient: ReturnType<typeof useQueryClient>) {
  let current = await queryClient.fetchQuery({
    queryKey: appQueryKeys.turn(turnId),
    queryFn: () => turnApi.get(turnId),
    staleTime: 0,
  })
  // The execution lifecycle can reach a terminal failure state just before
  // the worker commits the authoritative roundtrip response. Give that
  // persistence boundary a short, bounded reconciliation window.
  let failedRefreshes = 0
  let completedWithoutAnswerRefreshes = 0
  // The roundtrip status and assistant message are written by the same
  // continuation, but they can become visible to separate HTTP requests at
  // slightly different times. Do not treat a completed turn with no answer as
  // the final UI state while that persistence boundary is settling.
  while (current.status === TURN_STATUS.COMPLETED && !current.answer && completedWithoutAnswerRefreshes < 12) {
    await new Promise((resolve) => setTimeout(resolve, 250))
    current = await queryClient.fetchQuery({
      queryKey: appQueryKeys.turn(turnId),
      queryFn: () => turnApi.get(turnId),
      staleTime: 0,
    })
    completedWithoutAnswerRefreshes += 1
  }
  while (
    current.status === TURN_STATUS.QUEUED ||
    current.status === TURN_STATUS.RUNNING ||
    current.status === TURN_STATUS.WAITING_FOR_INPUT
  ) {
    if (current.status === TURN_STATUS.WAITING_FOR_INPUT) {
      const questions = await turnApi.questions(turnId)
      if (questions.length) break
    }
    await new Promise((resolve) => setTimeout(resolve, 500))
    current = await queryClient.fetchQuery({
      queryKey: appQueryKeys.turn(turnId),
      queryFn: () => turnApi.get(turnId),
      staleTime: 0,
    })
  }
  while (current.status === TURN_STATUS.FAILED && failedRefreshes < 3) {
    await new Promise((resolve) => setTimeout(resolve, 500))
    current = await queryClient.fetchQuery({
      queryKey: appQueryKeys.turn(turnId),
      queryFn: () => turnApi.get(turnId),
      staleTime: 0,
    })
    failedRefreshes += 1
  }
  return current
}

export function useAppState() {
  const queryClient = useQueryClient()
  const [sessionUserId, setSessionUserId] = useState<string | null>(null)
  const [selectedUserId, setSelectedUserId] = useState("")
  const [users, setUsers] = useState<UserProfile[]>([])
  const [activeId, setActiveId] = useState("")
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [dialog, setDialog] = useState<AppDialog>(null)
  const [modelConversationId, setModelConversationId] = useState<string | null>(null)
  const [optimisticMessages, setOptimisticMessages] = useState<Record<string, Message[]>>({})
  const [feedback, setFeedback] = useState<Record<string, FeedbackValue>>({})
  const [responseMode, setResponseMode] = useState<ResponseMode>(RESPONSE_MODE.POLLING)
  const [progressStatus, setProgressStatus] = useState<string | undefined>()
  const [pendingQuestions, setPendingQuestions] = useState<Question[]>([])
  const [allowQuestions, setAllowQuestions] = useState(false)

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
        const userId = profiles[0]?.user_id ?? "dev-user"
        const session = await authApi.createSession({ user_id: userId })
        if (cancelled) return
        setAccessToken(session.access_token)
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
  const messageQuery = useConversationMessagesQuery(sessionUserId, resolvedActiveId)
  const latestRoundtrip = messageQuery.data?.pages[0]?.items.at(-1)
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
  const activeSummary = conversations.find((conversation) => conversation.id === resolvedActiveId)
  const persistedRoundtripIds = useMemo(
    () => new Set(serverMessages.map((message) => message.roundtripId).filter((id): id is string => Boolean(id))),
    [serverMessages],
  )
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
    return !persistedRoundtripIds.has(message.roundtripId)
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
      }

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

  const waitForSelectedTurn = async (turnId: string) => {
    if (responseMode === RESPONSE_MODE.SSE) {
      try {
        const streamedTurn = await turnApi.streamEvents(turnId, {
          onEvent: (event: TurnEvent) => {
            setProgressStatus(event.message)
            const questions = event.status === TURN_STATUS.WAITING_FOR_INPUT ? (event.questions ?? []) : []
            setPendingQuestions(questions)
            queryClient.setQueryData(appQueryKeys.turnQuestions(event.turn_id), questions)
          },
        })
        if (streamedTurn?.status === TURN_STATUS.COMPLETED) {
          // The SSE envelope is a lifecycle projection. Re-read the persisted
          // turn so rendering always uses the authoritative assistant result.
          const authoritativeTurn = await queryClient.fetchQuery({
            queryKey: appQueryKeys.turn(turnId),
            queryFn: () => turnApi.get(turnId),
            staleTime: 0,
          })
          return authoritativeTurn.answer ? authoritativeTurn : waitForTurn(turnId, queryClient)
        }
        if (streamedTurn?.status === TURN_STATUS.FAILED) return waitForTurn(turnId, queryClient)
        if (streamedTurn && streamedTurn.status !== TURN_STATUS.QUEUED && streamedTurn.status !== TURN_STATUS.RUNNING)
          return streamedTurn
      } catch {
        // The stream is an optional transport. Preserve the established polling path if it is unavailable.
      }
    }
    return waitForTurn(turnId, queryClient)
  }

  const sendMessage = async (text: string, file?: File, questionsAllowed = false) => {
    if (busy) return
    setBusy(true)
    setProgressStatus(undefined)
    setPendingQuestions([])
    const conversationId = resolvedActiveId || (await createConversation()).id
    const userMessage: Message = {
      id: `pending-${Date.now()}`,
      role: MESSAGE_ROLE_USER,
      content: text,
      createdAt: new Date().toISOString(),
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
      setOptimisticMessages((current) => ({
        ...current,
        [conversationId]: (current[conversationId] ?? []).map((message) =>
          message.id === userMessage.id ? { ...message, roundtripId: turn.turn_id } : message,
        ),
      }))
      const completedTurn = turn.answer ? turn : await waitForSelectedTurn(turn.turn_id)
      if (completedTurn.status === TURN_STATUS.COMPLETED) {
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
      } else if (completedTurn.status === TURN_STATUS.FAILED) {
        setOptimisticMessages((current) => ({
          ...current,
          [conversationId]: [
            ...(current[conversationId] ?? []),
            {
              id: `${completedTurn.turn_id}-error`,
              role: MESSAGE_ROLE_ASSISTANT,
              content: "The request could not be completed.",
              createdAt: new Date().toISOString(),
              roundtripId: completedTurn.turn_id,
            },
          ],
        }))
      }
    } finally {
      setBusy(false)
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

    setBusy(true)
    setProgressStatus(undefined)
    try {
      const completedTurn = await waitForSelectedTurn(answered.turn_id)
      if (completedTurn.status === TURN_STATUS.COMPLETED) {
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
      }
    } finally {
      setBusy(false)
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
    if (busy) return
    setBusy(true)
    setProgressStatus(undefined)
    try {
      const replay = await turnApi.replay(turnId)
      if (!("conversation" in replay)) return
      const replayConversation = toConversation(replay.conversation, (replay.messages ?? []).map(toMessage))
      prependConversation(replay.conversation)
      setActiveId(replayConversation.id)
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
      setBusy(false)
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
    responseMode,
    setResponseMode,
    progressStatus,
    pendingQuestions: displayedQuestions,
    answerQuestion,
    allowQuestions,
    setAllowQuestions,
  }
}
