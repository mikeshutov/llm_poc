import { Menu } from "lucide-react"
import { Button } from "../ui/button"

type HeaderProps = { onOpenSidebar: () => void }

export function Header({ onOpenSidebar }: HeaderProps) {
  return (
    <header className="flex h-16 items-center justify-between border-b border-border px-5 sm:px-8">
      <Button aria-label="Open sidebar" className="lg:hidden" size="icon" variant="ghost" onClick={onOpenSidebar}><Menu size={19} /></Button>
      <div className="ml-auto flex items-center gap-2"><div className="h-7 w-7 rounded-full bg-[#d9c8b8]" /><span className="hidden text-sm font-medium sm:block">Guest</span></div>
    </header>
  )
}
