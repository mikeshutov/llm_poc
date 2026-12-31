import { MESSAGE_ROLE_ASSISTANT, MESSAGE_ROLE_USER } from "../constants/message-roles"
import { ATTACHMENT_STATUS, DEFAULT_CONVERSATION_TITLE, RESULT_BLOCK_KIND } from "../constants/domain-values"
import type { components } from "../api/generated"
import type { Agent, Conversation, Evidence, Message, ResultBlock, UserProfile } from "../types/domain"

export function toUser(profile: components["schemas"]["UserProfile"]): UserProfile {
  return {
    userId: profile.user_id,
    conversationCount: profile.conversation_count,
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

export function toConversation(
  conversation: components["schemas"]["Conversation"],
  messages: Message[] = [],
  modelConfig?: components["schemas"]["ModelConfig"],
): Conversation {
  return {
    id: conversation.conversation_id,
    title: conversation.title ?? DEFAULT_CONVERSATION_TITLE,
    summary: conversation.summary ?? undefined,
    createdAt: conversation.created_at ?? undefined,
    updatedAt: conversation.updated_at ?? conversation.created_at ?? new Date().toISOString(),
    messages,
    modelInherited: modelConfig?.inherited,
    modelProvider: conversation.model_provider ?? modelConfig?.provider ?? undefined,
    model: conversation.model ?? modelConfig?.model ?? undefined,
    status: conversation.status ?? "completed",
  }
}

export function toMessage(message: components["schemas"]["Message"]): Message {
  const metadata = message.metadata as {
    steering?: boolean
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
    attachments?: { asset_id?: string; filename?: string; content_type?: string }[]
  }
  const usage = metadata.usage
  const attachments = Array.isArray(metadata.attachments)
    ? metadata.attachments.flatMap((attachment) =>
        typeof attachment.filename === "string" && attachment.filename.trim()
          ? [
              {
                assetId: typeof attachment.asset_id === "string" ? attachment.asset_id : undefined,
                name: attachment.filename,
                type:
                  typeof attachment.content_type === "string" ? attachment.content_type : "application/octet-stream",
                status: ATTACHMENT_STATUS.READY,
              },
            ]
          : [],
      )
    : []
  const mappedMetadata = {
    steering: metadata.steering,
    provider: metadata.provider,
    model: metadata.model,
    ...(usage
      ? {
          inputTokens: usage.input_tokens,
          cachedInputTokens: usage.cached_input_tokens,
          outputTokens: usage.output_tokens,
          totalTokens: usage.total_tokens,
          totalLatencyMs: usage.total_latency_ms,
          estimatedCost: usage.computed_total_cost,
        }
      : {}),
  }
  const payload = message.payload ?? {}
  return {
    id: message.message_id,
    roundtripId: message.roundtrip_id ?? undefined,
    role: message.role === MESSAGE_ROLE_USER ? MESSAGE_ROLE_USER : MESSAGE_ROLE_ASSISTANT,
    content: message.content,
    createdAt: message.created_at ?? new Date().toISOString(),
    attachments: attachments.length ? attachments : undefined,
    metadata: metadata.steering || usage || metadata.model ? mappedMetadata : undefined,
    resultBlocks: toResultBlocks(payload, [], message.content),
    sources: toSources(payload),
    followUp: typeof payload.next_question === "string" ? payload.next_question : undefined,
  }
}

export function toRoundtripMessages(roundtrip: components["schemas"]["RoundtripMessages"]): Message[] {
  return roundtrip.messages.map(toMessage)
}

export function toAgent(agent: components["schemas"]["Agent"]): Agent {
  return {
    id: agent.agent_id,
    name: agent.name,
    description: agent.description ?? "",
    enabled: agent.configuration?.is_active ?? true,
  }
}

export function toAssistantMessage(
  turn: components["schemas"]["Turn"],
  sources: components["schemas"]["Source"][] = [],
): Message | undefined {
  if (!turn.answer) return undefined
  return {
    id: turn.turn_id,
    role: MESSAGE_ROLE_ASSISTANT,
    content: turn.answer,
    createdAt: turn.completed_at ?? new Date().toISOString(),
    roundtripId: turn.turn_id,
    resultBlocks: toResultBlocks(turn.payload ?? {}, turn.result_blocks ?? [], turn.answer),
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
      imageUrl:
        typeof source.metadata?.image_url === "string"
          ? source.metadata.image_url
          : typeof source.metadata?.imageUrl === "string"
            ? source.metadata.imageUrl
            : undefined,
      metadata: source.metadata ?? undefined,
    })),
  }
}

function toResultBlocks(
  payload: Record<string, unknown>,
  fallbackBlocks: Record<string, unknown>[] = [],
  canonicalContent?: string,
): ResultBlock[] {
  let rawBlocks: Record<string, unknown>[] = Array.isArray(payload.result)
    ? payload.result.filter((value): value is Record<string, unknown> => Boolean(value && typeof value === "object"))
    : fallbackBlocks
  if (canonicalContent && rawBlocks.length === 1) {
    rawBlocks = [{ ...rawBlocks[0], content: canonicalContent }]
  }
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
          supportedComponents: Array.isArray(item.supported_components)
            ? item.supported_components.filter((value): value is string => typeof value === "string")
            : [],
        }
      })
      .filter((item): item is Evidence => item !== null)
    return {
      id: `block-${index}`,
      content: typeof rawBlock.content === "string" ? rawBlock.content : undefined,
      kind: RESULT_BLOCK_KIND.MARKDOWN,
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
        imageUrl: typeof data.image_url === "string" ? data.image_url : undefined,
        metadata:
          item.metadata && typeof item.metadata === "object" ? (item.metadata as Record<string, unknown>) : undefined,
      },
    ]
  })
}
