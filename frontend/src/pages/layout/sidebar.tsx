import { useState } from "react"
import { Plus, Sparkles, Trash2, X } from "lucide-react"
import { Button } from "../../components/ui/button"
import { Dialog } from "../../components/ui/dialog"
import { formatDateTime } from "../../lib/date"
import { classNames } from "../../lib/utils"
import type { Conversation } from "../../types/domain"
import { ProviderCorner } from "../../components/conversation/provider-corner"

type SidebarProps = {
  conversations: Conversation[]
  activeConversation: string
  open: boolean
  onClose: () => void
  onNewSearch: () => void
  onSelectConversation: (id: string) => void
  onDeleteConversation: (id: string) => void
  onLoadMore?: () => void
  loadingMore?: boolean
}

export function Sidebar({
  conversations,
  activeConversation,
  open,
  onClose,
  onNewSearch,
  onSelectConversation,
  onDeleteConversation,
  onLoadMore,
  loadingMore = false,
}: SidebarProps) {
  const [pendingDelete, setPendingDelete] = useState<Conversation | null>(null)

  return (
    <>
      <div
        className={classNames("fixed inset-0 z-20 bg-black/20 lg:hidden", open ? "block" : "hidden")}
        onClick={onClose}
      />
      <aside
        className={classNames(
          "fixed inset-y-0 left-0 z-30 flex w-[280px] flex-col border-r border-border bg-charcoal px-4 py-5 transition-transform lg:translate-x-0",
          open ? "translate-x-0" : "-translate-x-full",
        )}
      >
        <div className="mb-6 flex items-center justify-between px-2">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-marble text-charcoal">
              <Sparkles size={16} />
            </div>
            <span className="text-[15px] font-semibold tracking-tight text-marble">LLM POC</span>
          </div>
          <Button aria-label="Close sidebar" className="lg:hidden" size="icon" variant="ghost" onClick={onClose}>
            <X size={17} />
          </Button>
        </div>
        <Button
          className="mb-5 w-full justify-start gap-2.5 bg-marble text-charcoal shadow-sm hover:bg-marble-bright"
          onClick={onNewSearch}
        >
          <Plus size={16} /> New conversation
        </Button>
        <div className="mb-3 px-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-marble-dim">
          Conversations
        </div>
        <nav
          aria-label="Conversations"
          className="scrollbar-themed min-h-0 flex-1 space-y-0.5 overflow-y-auto pr-1"
          onScroll={(event) => {
            const element = event.currentTarget
            if (element.scrollTop + element.clientHeight >= element.scrollHeight - 48 && !loadingMore) {
              onLoadMore?.()
            }
          }}
        >
          {conversations.length === 0 ? (
            <div className="px-2 py-6 text-center text-xs text-marble-faint">No conversations yet.</div>
          ) : (
            conversations.map((conversation) => (
              <div
                key={conversation.id}
                className={classNames(
                  "group relative flex items-center rounded-lg transition-colors",
                  activeConversation === conversation.id
                    ? "bg-marble text-charcoal shadow-sm"
                    : "text-marble-dim hover:bg-marble-bright/10 hover:text-marble",
                )}
              >
                <ProviderCorner provider={conversation.modelProvider} />
                <button
                  className="min-w-0 flex-1 rounded-lg pl-2 pr-3 py-2 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  type="button"
                  onClick={() => onSelectConversation(conversation.id)}
                >
                  <div className="truncate text-xs font-medium">{conversation.title}</div>
                  <div className="mt-0.5 text-[10px] text-marble-faint">{formatDateTime(conversation.updatedAt)}</div>
                </button>
                {conversation.status !== "completed" && (
                  <span
                    aria-label={
                      conversation.status === "waiting_for_input"
                        ? "Question pending"
                        : conversation.status === "failed"
                          ? "Error"
                          : "Running"
                    }
                    className={classNames(
                      "mr-2 flex shrink-0 items-center gap-1 text-[10px] font-bold",
                      conversation.status === "waiting_for_input"
                        ? "text-amber-400"
                        : conversation.status === "failed"
                          ? "text-red-400"
                          : "text-emerald-400",
                    )}
                  >
                    <span
                      aria-hidden="true"
                      className={classNames(
                        "h-1.5 w-1.5 rounded-full",
                        conversation.status === "waiting_for_input"
                          ? "bg-amber-400"
                          : conversation.status === "failed"
                            ? "bg-red-400"
                            : "bg-emerald-400",
                      )}
                    />
                    {conversation.status === "waiting_for_input"
                      ? "Question pending"
                      : conversation.status === "failed"
                        ? "Error"
                        : "Running"}
                  </span>
                )}
                <div className="pointer-events-none absolute right-1 top-1/2 z-10 hidden -translate-y-1/2 items-center rounded-md bg-charcoal/95 group-hover:flex">
                  <Button
                    aria-label={`Delete ${conversation.title}`}
                    size="icon"
                    variant="ghost"
                    className="pointer-events-auto text-marble hover:bg-marble/15 hover:text-marble"
                    onClick={() => setPendingDelete(conversation)}
                  >
                    <Trash2 size={13} />
                  </Button>
                </div>
              </div>
            ))
          )}
          {loadingMore && <div className="px-2 py-3 text-center text-xs text-marble-faint">Loading more…</div>}
        </nav>
        <Dialog
          open={pendingDelete !== null}
          title="Delete conversation?"
          description={`This will permanently delete “${pendingDelete?.title ?? "this conversation"}”.`}
          onClose={() => setPendingDelete(null)}
        >
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={() => setPendingDelete(null)}>
              Cancel
            </Button>
            <Button
              className="bg-red-700 text-white hover:bg-red-800"
              onClick={() => {
                if (pendingDelete) onDeleteConversation(pendingDelete.id)
                setPendingDelete(null)
              }}
            >
              Delete
            </Button>
          </div>
        </Dialog>
      </aside>
    </>
  )
}
