import { useState } from "react"
import { ConversationComposer } from "./conversation/conversation-composer"
import { MessageList } from "./conversation/message-list"
import type { Conversation } from "../types/domain"

type ConversationPageProps = {
  conversation: Conversation
  onSend: (text: string, file?: File) => void
  onFeedback: (messageId: string, value: "up" | "down") => void
  onReplay: (messageId: string) => void
  busy?: boolean
}

export function ConversationPage({ conversation, onSend, onFeedback, onReplay, busy = false }: ConversationPageProps) {
  const [showIntro, setShowIntro] = useState(conversation.messages.length === 0)
  return (
    <section className="mx-auto flex min-h-[calc(100vh-4rem)] w-full max-w-4xl flex-col px-5 py-8 sm:px-10">
      <div className="mb-6 flex items-center justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-[0.14em] text-marble-muted">Conversation</p>
          <h1 className="mt-2 text-2xl font-semibold tracking-[-0.03em]">{conversation.title}</h1>
        </div>
      </div>
      {showIntro && (
        <div className="mb-8 rounded-xl border border-charcoal-subtle-border bg-charcoal-surface p-6">
          <p className="text-sm font-medium text-marble-muted">LLM POC</p>
          <h2 className="mt-2 text-2xl font-semibold">What are you looking for?</h2>
          <p className="mt-3 max-w-xl text-sm leading-6 text-marble-dim">
            Ask questions, explore ideas, and get a clear response tailored to your needs.
          </p>
        </div>
      )}
      <div className="flex-1">
        {conversation.messages.length ? (
          <MessageList messages={conversation.messages} onFeedback={onFeedback} onReplay={onReplay} />
        ) : (
          <div className="flex min-h-40 items-center justify-center text-sm text-marble-dim">
            Start a conversation below.
          </div>
        )}
      </div>
      <div className="mt-8">
        <ConversationComposer
          disabled={busy}
          onSubmit={(text, file) => {
            setShowIntro(false)
            onSend(text, file)
          }}
        />
        <p className="mt-2 text-center text-[11px] text-marble-faint">Enter to send Â· Shift+Enter for a new line</p>
      </div>
    </section>
  )
}
