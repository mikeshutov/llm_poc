import { useEffect, useState } from "react"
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
import { Dialog } from "../ui/dialog"
import { Paperclip } from "lucide-react"
import { fileApi } from "../../api"

function AttachmentPreview({ attachment }: { attachment: NonNullable<Message["attachments"]>[number] }) {
  const [previewUrl, setPreviewUrl] = useState<string>()
  const [previewOpen, setPreviewOpen] = useState(false)
  const isImage = attachment.type.startsWith("image/")

  useEffect(() => {
    if (!isImage || !attachment.assetId) return
    let objectUrl: string | undefined
    let cancelled = false
    void fileApi
      .content(attachment.assetId)
      .then((blob) => {
        if (cancelled) return
        objectUrl = URL.createObjectURL(blob)
        setPreviewUrl(objectUrl)
      })
      .catch(() => undefined)
    return () => {
      cancelled = true
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [attachment.assetId, isImage])

  return (
    <div className="flex max-w-48 flex-col overflow-hidden rounded-md border border-marble/15 bg-charcoal/40">
      {previewUrl ? (
        <button
          type="button"
          className="cursor-zoom-in focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-warm-accent"
          onClick={() => setPreviewOpen(true)}
          aria-label={`Preview ${attachment.name}`}
        >
          <img src={previewUrl} alt={attachment.name} className="h-24 w-48 object-cover" />
        </button>
      ) : null}
      <div className="flex items-center gap-1.5 px-2 py-1 text-xs text-marble-dim">
        <Paperclip size={12} />
        <span className="truncate" title={attachment.name}>
          {attachment.name}
        </span>
      </div>
      <Dialog open={previewOpen} title={attachment.name} onClose={() => setPreviewOpen(false)}>
        {previewUrl && <img src={previewUrl} alt={attachment.name} className="max-h-[70vh] w-full object-contain" />}
      </Dialog>
    </div>
  )
}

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
                      <>
                        <p className="whitespace-pre-wrap leading-6">{message.content}</p>
                        {message.attachments?.length ? (
                          <div className="mt-3 flex flex-wrap gap-2">
                            {message.attachments.map((attachment) => (
                              <AttachmentPreview
                                key={`${message.id}-${attachment.assetId ?? attachment.name}`}
                                attachment={attachment}
                              />
                            ))}
                          </div>
                        ) : null}
                      </>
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
