import { Plus, Settings2, Sparkles, Trash2, X } from "lucide-react"
import { Button } from "../../components/ui/button"
import { formatDateTime } from "../../lib/date"
import { classNames } from "../../lib/utils"
import type { Conversation } from "../../types/domain"

type SidebarProps = {
  conversations: Conversation[]
  activeConversation: string
  open: boolean
  onClose: () => void
  onNewSearch: () => void
  onSelectConversation: (id: string) => void
  onDeleteConversation: (id: string) => void
  onOpenModelConfig: (id: string) => void
}

export function Sidebar({
  conversations,
  activeConversation,
  open,
  onClose,
  onNewSearch,
  onSelectConversation,
  onDeleteConversation,
  onOpenModelConfig,
}: SidebarProps) {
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
        <nav aria-label="Conversations" className="space-y-1 overflow-y-auto">
          {conversations.map((conversation) => (
            <div
              key={conversation.id}
              className={classNames(
                "group flex items-center rounded-lg transition-colors",
                activeConversation === conversation.id
                  ? "bg-marble text-charcoal shadow-sm"
                  : "text-marble-dim hover:bg-marble-bright/10 hover:text-marble",
              )}
            >
              <button
                className="min-w-0 flex-1 px-3 py-2.5 text-left"
                onClick={() => onSelectConversation(conversation.id)}
              >
                <div className="truncate text-[13px] font-medium">{conversation.title}</div>
                <div className="mt-1 text-[11px] text-marble-faint">{formatDateTime(conversation.updatedAt)}</div>
              </button>
              <div className="hidden pr-1 group-hover:flex">
                <Button
                  aria-label={`Conversation settings for ${conversation.title}`}
                  size="icon"
                  variant="ghost"
                  onClick={() => onOpenModelConfig(conversation.id)}
                >
                  <Settings2 size={13} />
                </Button>
                <Button
                  aria-label={`Delete ${conversation.title}`}
                  size="icon"
                  variant="ghost"
                  onClick={() => onDeleteConversation(conversation.id)}
                >
                  <Trash2 size={13} />
                </Button>
              </div>
            </div>
          ))}
        </nav>
      </aside>
    </>
  )
}
