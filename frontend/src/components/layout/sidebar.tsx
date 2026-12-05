import { Plus, Settings2, Sparkles, X } from "lucide-react"
import { Button } from "../ui/button"
import { classNames } from "../../lib/utils"
import type { Conversation } from "../../types/conversation"

type SidebarProps = {
  conversations: Conversation[]
  activeConversation: number
  open: boolean
  onClose: () => void
  onNewSearch: () => void
  onSelectConversation: (index: number) => void
}

export function Sidebar({ conversations, activeConversation, open, onClose, onNewSearch, onSelectConversation }: SidebarProps) {
  return (
    <>
      {open && <button aria-label="Close sidebar" className="fixed inset-0 z-20 bg-black/20 lg:hidden" onClick={onClose} />}
      <aside className={classNames("fixed inset-y-0 left-0 z-30 flex w-[280px] flex-col border-r border-border bg-[#292927] px-4 py-5 transition-transform lg:translate-x-0", open ? "translate-x-0" : "-translate-x-full")}>
        <div className="mb-8 flex items-center justify-between px-2">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#f4f1e9] text-[#292927]"><Sparkles size={16} /></div>
            <span className="text-[15px] font-semibold tracking-tight text-[#f4f1e9]">LLM POC</span>
          </div>
          <Button aria-label="Close sidebar" className="lg:hidden" size="icon" variant="ghost" onClick={onClose}><X size={17} /></Button>
        </div>
        <Button className="mb-7 w-full justify-start gap-2.5 bg-[#f4f1e9] text-[#292927] shadow-sm hover:bg-white" onClick={onNewSearch}><Plus size={16} /> New search</Button>
        <div className="mb-3 px-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-[#aaa79e]">Recent searches</div>
        <nav aria-label="Recent searches" className="space-y-1">
          {conversations.map((conversation, index) => (
            <button key={conversation.title} onClick={() => onSelectConversation(index)} className={classNames("w-full rounded-lg px-3 py-2.5 text-left transition-colors", activeConversation === index ? "bg-[#f4f1e9] text-[#292927] shadow-sm" : "text-[#aaa79e] hover:bg-white/10 hover:text-[#f4f1e9]")}>
              <div className="truncate text-[13px] font-medium">{conversation.title}</div>
              <div className="mt-1 text-[11px] text-muted-foreground">{conversation.date}</div>
            </button>
          ))}
        </nav>
        <div className="mt-auto space-y-1 border-t border-border pt-4">
          <Button className="w-full justify-start text-[#aaa79e] hover:bg-white/10 hover:text-[#f4f1e9]" variant="ghost"><Settings2 size={16} /> Settings</Button>
        </div>
      </aside>
    </>
  )
}
