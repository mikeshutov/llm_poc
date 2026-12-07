import { useState } from "react"
import { ConversationComposer } from "../components/conversation/conversation-composer"

export function SearchWorkspace() {
  const [draft, setDraft] = useState("")
  return (
    <section className="mx-auto max-w-3xl px-6 py-12">
      <p className="mb-3 text-sm font-medium text-marble-muted">Conversation</p>
      <h1 className="mb-6 text-3xl font-semibold">What are you looking for?</h1>
      <ConversationComposer value={draft} onChange={setDraft} onSubmit={(text) => setDraft(text)} />
      <div className="mt-6 flex flex-wrap gap-2">
        <button
          className="rounded-full border border-border px-3 py-2 text-xs"
          onClick={() => setDraft("summarize this document")}
        >
          summarize this document
        </button>
        <button
          className="rounded-full border border-border px-3 py-2 text-xs"
          onClick={() => setDraft("help me plan this")}
        >
          help me plan this
        </button>
      </div>
    </section>
  )
}
