import { ChevronDown, BriefcaseBusiness, Menu, UserRound, Users } from "lucide-react"
import { Button } from "../../components/ui/button"
import { DEFAULT_CONVERSATION_TITLE } from "../../constants/domain-values"
import { useState, type ReactNode } from "react"
import type { UserProfile } from "../../types/domain"

type HeaderProps = {
  conversationTitle?: string
  users: UserProfile[]
  selectedUserId: string
  onOpenSidebar: () => void
  onSelectUser: (id: string) => void
  onNewUser: () => void
  onOpenProfile: () => void
  onOpenAgents: () => void
  onOpenJobs: () => void
}

export function Header({
  conversationTitle = DEFAULT_CONVERSATION_TITLE,
  users,
  selectedUserId,
  onOpenSidebar,
  onSelectUser,
  onNewUser,
  onOpenProfile,
  onOpenAgents,
  onOpenJobs,
}: HeaderProps) {
  const [menuOpen, setMenuOpen] = useState(false)
  const selectedUser = users.find((user) => user.userId === selectedUserId) ?? users[0]
  return (
    <header className="flex h-16 items-center justify-between border-b border-border px-5 sm:px-8">
      <div className="flex min-w-0 items-center gap-3">
        <Button aria-label="Open sidebar" className="lg:hidden" size="icon" variant="ghost" onClick={onOpenSidebar}>
          <Menu size={19} />
        </Button>
        <h1 className="truncate text-sm font-semibold text-marble" title={conversationTitle}>
          {conversationTitle}
        </h1>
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
