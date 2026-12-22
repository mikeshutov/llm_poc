import { useState } from "react"
import { MESSAGE_ROLE_THINKING, MESSAGE_ROLE_USER } from "../../constants/message-roles"
import type { FeedbackValue } from "../../constants/domain-values"
import { AssistantResult } from "./assistant-result"
import { MessageActions } from "./message-actions"
import { FeedbackDialog } from "./feedback-dialog"
import { SourcesDialog } from "./sources-dialog"
import { formatDateTime } from "../../lib/date"
import type { Message, Source } from "../../types/domain"
import { SpeakerHeading } from "../ui/speaker-heading"
import { Badge } from "../ui/badge"

type MessageListProps = {
  messages: Message[]
  onFeedback: (messageId: string, value: FeedbackValue) => void
  onReplay: (messageId: string) => void
}

export function MessageList({ messages, onFeedback, onReplay }: MessageListProps) {
  const [sources, setSources] = useState<Source[] | null>(null)
  const [feedback, setFeedback] = useState<{ messageId: string; value: FeedbackValue } | null>(null)

  const roundtrips = messages.reduce<Array<{ id: string; roundtripId?: string; user?: Message; assistant?: Message }>>(
    (groups, message) => {
      if (message.role === MESSAGE_ROLE_USER) {
        groups.push({ id: message.id, roundtripId: message.roundtripId, user: message })
        return groups
      }

      const group = [...groups]
        .reverse()
        .find((candidate) => candidate.roundtripId === message.roundtripId && !candidate.assistant)
      if (group) group.assistant = message
      else groups.push({ id: message.id, roundtripId: message.roundtripId, assistant: message })
      return groups
    },
    [],
  )

  return (
    <>
      <div className="space-y-6" data-testid="message-list">
        {roundtrips.map((roundtrip) => (
          <div key={roundtrip.id} className="space-y-6 first:pt-6 last:pb-6">
            {[roundtrip.user, roundtrip.assistant]
              .filter((message): message is Message => Boolean(message))
              .map((message) =>
                message.role === MESSAGE_ROLE_THINKING ? (
                  <div key={message.id} className="text-sm italic text-marble-dim">
                    {message.content}
                  </div>
                ) : (
                  <article
                    key={message.id}
                    className={
                      message.role === MESSAGE_ROLE_USER
                        ? "ml-auto max-w-3xl rounded-2xl rounded-br-md bg-charcoal-raised px-4 py-3 text-sm text-marble"
                        : "max-w-4xl rounded-2xl rounded-bl-md border border-charcoal-subtle-border bg-charcoal-surface px-4 py-3 text-sm text-marble"
                    }
                  >
                    <SpeakerHeading timestamp={formatDateTime(message.createdAt)}>
                      {message.role === MESSAGE_ROLE_USER ? (
                        <span className="flex items-center gap-2">
                          <span>You</span>
                          {message.metadata?.steering && <Badge variant="accent">Steering</Badge>}
                        </span>
                      ) : (
                        "Assistant"
                      )}
                    </SpeakerHeading>
                    {message.role === MESSAGE_ROLE_USER ? (
                      <p className="whitespace-pre-wrap leading-6">{message.content}</p>
                    ) : (
                      <>
                        <AssistantResult blocks={message.resultBlocks} content={message.content} />
                        {message.followUp && (
                          <div className="mt-4 rounded-lg border-l-2 border-warm-accent bg-marble-surface px-3 py-2 text-sm text-marble-text">
                            {message.followUp}
                          </div>
                        )}
                        <MessageActions
                          message={message}
                          onSources={() => setSources(message.sources ?? [])}
                          onFeedback={(value) => setFeedback({ messageId: message.id, value })}
                          onReplay={() => onReplay(message.id)}
                        />
                      </>
                    )}
                  </article>
                ),
              )}
          </div>
        ))}
      </div>
      <SourcesDialog sources={sources} onClose={() => setSources(null)} />
      <FeedbackDialog
        feedback={feedback}
        onClose={() => setFeedback(null)}
        onSave={(value) => {
          if (feedback) onFeedback(feedback.messageId, value)
          setFeedback(null)
        }}
      />
    </>
  )
}
