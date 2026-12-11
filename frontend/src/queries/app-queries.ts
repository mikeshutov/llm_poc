import { useInfiniteQuery, useQuery } from "@tanstack/react-query"
import { agentApi, conversationApi, fileApi, identityApi, turnApi } from "../api"
import { TURN_STATUS } from "../constants/domain-values"

export const appQueryKeys = {
  profile: (userId: string) => ["profile", userId] as const,
  agents: ["agents"] as const,
  files: (userId: string) => ["files", userId] as const,
  conversations: (userId: string) => ["conversations", userId] as const,
  conversationMessages: (userId: string, conversationId: string) =>
    ["conversation-messages", userId, conversationId] as const,
  conversationModel: (userId: string, conversationId: string) =>
    ["conversation-model", userId, conversationId] as const,
  turn: (turnId: string) => ["turn", turnId] as const,
  turnQuestions: (turnId: string) => ["turn-questions", turnId] as const,
}

export function useProfileQuery(userId: string | null) {
  return useQuery({
    queryKey: appQueryKeys.profile(userId ?? ""),
    queryFn: identityApi.get,
    enabled: Boolean(userId),
    staleTime: 60_000,
  })
}

export function useAgentsQuery(enabled = true) {
  return useQuery({ queryKey: appQueryKeys.agents, queryFn: agentApi.list, enabled, staleTime: 5 * 60_000 })
}

export function useFilesQuery(userId: string | null) {
  return useQuery({
    queryKey: appQueryKeys.files(userId ?? ""),
    queryFn: fileApi.list,
    enabled: Boolean(userId),
    staleTime: 30_000,
  })
}

export function useConversationsQuery(userId: string | null) {
  return useInfiniteQuery({
    queryKey: appQueryKeys.conversations(userId ?? ""),
    queryFn: ({ pageParam }) => conversationApi.list(20, pageParam),
    initialPageParam: null as string | null,
    getNextPageParam: (lastPage) => (lastPage.has_more ? (lastPage.previous_cursor ?? undefined) : undefined),
    enabled: Boolean(userId),
    staleTime: 30_000,
  })
}

export function useConversationMessagesQuery(userId: string | null, conversationId: string) {
  return useInfiniteQuery({
    queryKey: appQueryKeys.conversationMessages(userId ?? "", conversationId),
    queryFn: ({ pageParam }) => conversationApi.messages(conversationId, 10, pageParam),
    initialPageParam: null as string | null,
    getNextPageParam: (lastPage) => (lastPage.has_more ? (lastPage.previous_cursor ?? undefined) : undefined),
    enabled: Boolean(userId) && Boolean(conversationId),
    staleTime: 30_000,
  })
}

export function useConversationModelQuery(userId: string | null, conversationId: string) {
  return useQuery({
    queryKey: appQueryKeys.conversationModel(userId ?? "", conversationId),
    queryFn: () => conversationApi.modelConfig(conversationId),
    enabled: Boolean(userId) && Boolean(conversationId),
    staleTime: 30_000,
  })
}

export function useTurnQuery(turnId: string | null, enabled = true) {
  return useQuery({
    queryKey: appQueryKeys.turn(turnId ?? ""),
    queryFn: () => turnApi.get(turnId ?? ""),
    enabled: enabled && Boolean(turnId),
    refetchInterval: (query) => {
      const status = query.state.data?.status
      return status === TURN_STATUS.QUEUED || status === TURN_STATUS.RUNNING ? 500 : false
    },
  })
}

export function useTurnQuestionsQuery(turnId: string | null, enabled = true) {
  return useQuery({
    queryKey: appQueryKeys.turnQuestions(turnId ?? ""),
    queryFn: () => turnApi.questions(turnId ?? ""),
    enabled: enabled && Boolean(turnId),
    staleTime: 0,
    refetchOnMount: "always",
  })
}
