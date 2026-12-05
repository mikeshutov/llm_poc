import { useState } from "react"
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
  return (
    <>
      <div className="space-y-7">
        {messages.map((message) =>
          message.role === "thinking" ? (
            <div key={message.id} className="text-sm italic text-marble-dim">
              {message.content}
            </div>
          ) : (
            <article
              key={message.id}
              className={
                message.role === "user"
                  ? "ml-auto max-w-2xl rounded-2xl rounded-br-md bg-charcoal-raised px-4 py-3 text-sm text-marble"
                  : "max-w-3xl"
              }
            >
              <div className="mb-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-marble-dim">
                {message.role === "user" ? "You" : "Assistant"}
              </div>
              {message.role === "user" ? (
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
