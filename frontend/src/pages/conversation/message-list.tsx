import { useState } from "react"
import { MESSAGE_ROLE_THINKING, MESSAGE_ROLE_USER } from "../../constants/message-roles"
import { AssistantResult } from "./assistant-result"
import { MessageActions } from "./message-actions"
import { FeedbackDialog } from "./dialogs/feedback-dialog"
import { SourcesDialog } from "./dialogs/sources-dialog"
import type { Message, Source } from "../../types/domain"

type MessageListProps = {
  messages: Message[]
  onFeedback: (messageId: string, value: "up" | "down") => void
  onReplay: (messageId: string) => void
}

export function MessageList({ messages, onFeedback, onReplay }: MessageListProps) {
  const [sources, setSources] = useState<Source[] | null>(null)
  const [feedback, setFeedback] = useState<{ messageId: string; value: "up" | "down" } | null>(null)

  // Conversation history is roundtrip-based: one user request followed by
  // its assistant response. Keep that relationship explicit at render time
  // instead of relying on adjacent entries in the flattened message array.
  const roundtrips = messages.reduce<Array<{ id: string; user?: Message; assistant?: Message }>>((groups, message) => {
    const id = message.roundtripId ?? message.id
    let group = groups.find((candidate) => candidate.id === id)
    if (!group) {
      group = { id }
      groups.push(group)
    }
    if (message.role === MESSAGE_ROLE_USER) group.user = message
    else group.assistant = message
    return groups
  }, [])

  return (
    <>
      <div className="space-y-7" data-testid="message-list">
        {roundtrips.map((roundtrip) => (
          <div key={roundtrip.id} className="space-y-7 first:pt-[10px] last:pb-[10px]">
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
                        ? "ml-auto max-w-2xl rounded-2xl rounded-br-md bg-charcoal-raised px-4 py-3 text-sm text-marble"
                        : "max-w-3xl rounded-2xl rounded-bl-md border border-charcoal-subtle-border bg-charcoal-surface px-4 py-3 text-sm text-marble"
                    }
                  >
                    <div className="mb-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-marble-dim">
                      {message.role === MESSAGE_ROLE_USER ? "You" : "Assistant"}
                    </div>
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
