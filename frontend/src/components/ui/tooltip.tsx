import { useState, type ReactNode } from "react"
import { KEYBOARD_KEY } from "../../constants/keyboard-keys"

type TooltipProps = {
  content: ReactNode
  children: ReactNode
}

export function Tooltip({ content, children }: TooltipProps) {
  const [open, setOpen] = useState(false)

  if (!content) return <>{children}</>

  return (
    <span className="group relative inline-flex focus-within:z-10">
      <span
        tabIndex={0}
        role="button"
        aria-expanded={open}
        className="outline-none"
        onClick={() => setOpen((visible) => !visible)}
        onKeyDown={(event) => {
          if (event.key === KEYBOARD_KEY.ENTER || event.key === KEYBOARD_KEY.SPACE) {
            event.preventDefault()
            setOpen((visible) => !visible)
          }
          if (event.key === KEYBOARD_KEY.ESCAPE) setOpen(false)
        }}
      >
        {children}
      </span>
      <span
        role="tooltip"
        className={`pointer-events-none absolute bottom-full left-1/2 z-20 mb-2 -translate-x-1/2 whitespace-nowrap rounded-md border border-charcoal-subtle-border bg-charcoal-surface px-2.5 py-1.5 text-xs font-normal normal-case tracking-normal text-marble shadow-lg transition-opacity ${
          open
            ? "visible opacity-100"
            : "invisible opacity-0 group-hover:visible group-hover:opacity-100 group-focus-within:visible group-focus-within:opacity-100"
        }`}
      >
        {content}
      </span>
    </span>
  )
}
