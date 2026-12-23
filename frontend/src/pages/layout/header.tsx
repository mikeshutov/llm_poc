import { ChevronDown, BriefcaseBusiness, FolderOpen, Menu, UserRound, Users } from "lucide-react"
import { Button } from "../../components/ui/button"
import { DEFAULT_CONVERSATION_TITLE } from "../../constants/domain-values"
import { formatDateTime } from "../../lib/date"
import { Popover } from "../../components/ui/popover"
import { KEYBOARD_KEY } from "../../constants/keyboard-keys"
import { useState, type ReactNode } from "react"
import type { Conversation, UserProfile } from "../../types/domain"

const CONVERSATION_STATUS_LABELS: Record<string, string | null> = {
  waiting_for_input: "Waiting for input",
  running: "Running",
  failed: "Error",
  completed: null,
}

type HeaderProps = {
  conversation: Conversation
  users: UserProfile[]
  selectedUserId: string
  onOpenSidebar: () => void
  onSelectUser: (id: string) => void
  onNewUser: () => void
  onOpenProfile: () => void
  onOpenAgents: () => void
  onOpenJobs: () => void
  onOpenFiles: () => void
}

export function Header({
  conversation,
  users,
  selectedUserId,
  onOpenSidebar,
  onSelectUser,
  onNewUser,
  onOpenProfile,
  onOpenAgents,
  onOpenJobs,
  onOpenFiles,
}: HeaderProps) {
  const [menuOpen, setMenuOpen] = useState(false)
  const [historyOpen, setHistoryOpen] = useState(false)
  const selectedUser = users.find((user) => user.userId === selectedUserId) ?? users[0]
  const conversationTitle = conversation.title || DEFAULT_CONVERSATION_TITLE
  const conversationSummary = conversation.summary
  const hasConversationSummary = Boolean(conversationSummary?.trim())
  const conversationStatus = conversation.status ?? "completed"
  const conversationStatusLabel = CONVERSATION_STATUS_LABELS[conversationStatus] ?? null
  return (
    <header className="flex h-16 items-center justify-between border-b border-border px-5 sm:px-8">
      <div className="flex min-w-0 items-center gap-3">
        <Button aria-label="Open sidebar" className="lg:hidden" size="icon" variant="ghost" onClick={onOpenSidebar}>
          <Menu size={19} />
        </Button>
        <div className="min-w-0">
          <div className="flex min-w-0 items-center gap-2">
            <h1 className="truncate text-sm font-semibold text-marble" title={conversationTitle}>
              {conversationTitle}
            </h1>
            {hasConversationSummary && (
              <Popover
                open={historyOpen}
                onClose={() => setHistoryOpen(false)}
                content={
                  <div className="space-y-1">
                    <div className="text-[10px] font-semibold uppercase tracking-[0.14em] text-marble-dim">
                      Conversation summary
                    </div>
                    <div className="whitespace-pre-line text-left">{conversationSummary?.trim()}</div>
                  </div>
                }
              >
                <span
                  className="shrink-0 cursor-help text-[10px] text-marble-faint"
                  onClick={() => setHistoryOpen((open) => !open)}
                  onMouseEnter={() => setHistoryOpen(true)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(event) => {
                    if (event.key === KEYBOARD_KEY.ENTER || event.key === KEYBOARD_KEY.SPACE) {
                      event.preventDefault()
                      setHistoryOpen((open) => !open)
                    }
                  }}
                >
                  Summary
                </span>
              </Popover>
            )}
          </div>
          <div className="mt-0.5 flex items-center gap-2 text-[10px] text-marble-faint">
            {conversation.createdAt && <span>Started {formatDateTime(conversation.createdAt)}</span>}
            {conversationStatusLabel && (
              <span
                aria-label={`Conversation status: ${conversationStatusLabel}`}
                className={
                  conversation.status === "waiting_for_input"
                    ? "text-amber-300"
                    : conversation.status === "failed"
                      ? "text-red-300"
                      : "text-emerald-300"
                }
              >
                {conversationStatusLabel}
              </span>
            )}
          </div>
        </div>
      </div>
      <div className="relative ml-auto">
        <Button
          aria-label={`Open user menu for ${selectedUser?.displayName ?? "Guest"}`}
          aria-expanded={menuOpen}
          aria-haspopup="menu"
          className="gap-2"
          variant="ghost"
          onClick={() => setMenuOpen((open) => !open)}
        >
          <div className="h-7 w-7 rounded-full bg-avatar" />
          <span className="hidden text-sm font-medium sm:block">{selectedUser?.displayName ?? "Guest"}</span>
          <ChevronDown size={14} />
        </Button>
        {menuOpen && (
          <div
            className="absolute right-0 top-11 z-40 w-56 rounded-lg border border-charcoal-border bg-charcoal-surface p-2 text-marble shadow-xl shadow-black/30"
            role="menu"
          >
            <MenuItem
              icon={<UserRound size={14} />}
              label="New user"
              onClick={() => {
                onNewUser()
                setMenuOpen(false)
              }}
            />
            <div className="px-1">
              <label
                className="block px-1 pb-1 text-[11px] font-semibold uppercase tracking-[0.14em] text-marble-dim"
                htmlFor="user-switcher"
              >
                Switch user
              </label>
              <select
                aria-label="Select user"
                className="select-themed w-full rounded-md border border-charcoal-border bg-charcoal px-2 py-2 pr-2 text-xs text-marble"
                id="user-switcher"
                value={selectedUserId}
                onChange={(event) => {
                  onSelectUser(event.target.value)
                  setMenuOpen(false)
                }}
              >
                {users.map((user) => (
                  <option key={user.userId} value={user.userId}>
                    {user.displayName}
                  </option>
                ))}
              </select>
            </div>
            <div className="my-2 border-t border-charcoal-border" />
            <MenuItem
              icon={<UserRound size={14} />}
              label="Profile details"
              onClick={() => {
                onOpenProfile()
                setMenuOpen(false)
              }}
            />
            <MenuItem
              icon={<Users size={14} />}
              label="User agents"
              onClick={() => {
                onOpenAgents()
                setMenuOpen(false)
              }}
            />
            <MenuItem
              icon={<FolderOpen size={14} />}
              label="Files"
              onClick={() => {
                onOpenFiles()
                setMenuOpen(false)
              }}
            />
            <MenuItem
              icon={<BriefcaseBusiness size={14} />}
              label="Jobs"
              onClick={() => {
                onOpenJobs()
                setMenuOpen(false)
              }}
            />
          </div>
        )}
      </div>
    </header>
  )
}

function MenuItem({ icon, label, onClick }: { icon: ReactNode; label: string; onClick: () => void }) {
  return (
    <Button
      className="h-auto w-full justify-start rounded-md px-2 py-2 text-left text-sm hover:bg-charcoal-hover"
      variant="ghost"
      role="menuitem"
      onClick={onClick}
    >
      {icon}
      {label}
    </Button>
  )
}
