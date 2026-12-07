import { useEffect, useRef, type ReactNode } from "react"

type PopoverProps = {
  open: boolean
  onClose: () => void
  content: ReactNode
  children: ReactNode
}

export function Popover({ open, onClose, content, children }: PopoverProps) {
  const containerRef = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    if (!open) return

    const handlePointerDown = (event: PointerEvent) => {
      if (event.target instanceof Node && !containerRef.current?.contains(event.target)) onClose()
    }
    document.addEventListener("pointerdown", handlePointerDown)

    return () => {
      document.removeEventListener("pointerdown", handlePointerDown)
    }
  }, [onClose, open])

  return (
    <span ref={containerRef} className="relative inline-flex">
      {children}
      {open && (
        <span
          role="dialog"
          className="absolute left-0 top-full z-50 mt-3 w-[42rem] max-w-[calc(100vw-2rem)] rounded-lg border border-charcoal-subtle-border bg-charcoal-surface p-3 text-xs font-normal normal-case tracking-normal text-marble shadow-xl shadow-black/30"
        >
          {content}
        </span>
      )}
    </span>
  )
}
