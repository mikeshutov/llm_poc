import { useEffect, useRef } from "react"
import { ThinkingBubble } from "../components/ui/thinking-bubble"
import { ConversationComposer } from "./conversation/conversation-composer"
import { MessageList } from "./conversation/message-list"
import type { Conversation } from "../types/domain"

type ConversationPageProps = {
  conversation: Conversation
  onSend: (text: string, file?: File) => void
  onFeedback: (messageId: string, value: "up" | "down") => void
  onReplay: (messageId: string) => void
  modelLabel?: string
  onOpenModelConfig?: () => void
  busy?: boolean
}

export function ConversationPage({
  conversation,
  onSend,
  onFeedback,
  onReplay,
  modelLabel,
  onOpenModelConfig,
  busy = false,
}: ConversationPageProps) {
  const showIntro = conversation.messages.length === 0
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (busy && scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight
  }, [busy])

  return (
    <section className="mx-auto flex h-[calc(100vh-4rem)] min-h-0 w-full max-w-4xl flex-col px-5 py-6 sm:px-10">
      <div ref={scrollRef} className="scrollbar-hidden min-h-0 flex-1 overflow-y-auto pr-1">
        {showIntro && (
          <div className="mb-8 rounded-xl border border-charcoal-subtle-border bg-charcoal-surface p-6">
            <p className="text-sm font-medium text-marble-muted">LLM POC</p>
            <h2 className="mt-2 text-2xl font-semibold">What are you looking for?</h2>
            <p className="mt-3 max-w-xl text-sm leading-6 text-marble-dim">
              Ask questions, explore ideas, and get a clear response tailored to your needs.
            </p>
          </div>
        )}
        {conversation.messages.length ? (
          <>
            <MessageList messages={conversation.messages} onFeedback={onFeedback} onReplay={onReplay} />
          </>
        ) : (
          <div className="flex min-h-40 items-center justify-center text-sm text-marble-dim">
            Start a conversation below.
          </div>
        )}
        <ThinkingBubble visible={busy} />
      </div>
      <div className="shrink-0 pt-4">
        <ConversationComposer
          disabled={busy}
          onSubmit={(text, file) => {
            onSend(text, file)
          }}
          modelLabel={modelLabel}
          onOpenModelConfig={onOpenModelConfig}
        />
        <p className="mt-2 text-center text-[11px] text-marble-faint">Enter to send Â· Shift+Enter for a new line</p>
      </div>
    </section>
  )
}
