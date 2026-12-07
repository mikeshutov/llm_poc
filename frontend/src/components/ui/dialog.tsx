import { X } from "lucide-react"
import { createPortal } from "react-dom"
import { Button } from "./button"

type DialogProps = {
  open: boolean
  title: string
  description?: string
  onClose: () => void
  children: React.ReactNode
}

export function Dialog({ open, title, description, onClose, children }: DialogProps) {
  if (!open) return null
  return createPortal(
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
      aria-label={title}
    >
      <div className="max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-xl border border-charcoal-border bg-charcoal-surface p-6 text-marble shadow-2xl shadow-black/40">
        <div className="mb-6 flex items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold tracking-tight">{title}</h2>
            {description && <p className="mt-1 text-sm text-marble-dim">{description}</p>}
          </div>
          <Button aria-label="Close dialog" size="icon" variant="ghost" onClick={onClose}>
            <X size={17} />
          </Button>
        </div>
        {children}
      </div>
    </div>,
    document.body,
  )
}
