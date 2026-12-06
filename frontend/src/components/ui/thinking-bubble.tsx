import { LoaderCircle } from "lucide-react"

type ThinkingBubbleProps = {
  visible: boolean
  label?: string
}

export function ThinkingBubble({ visible, label = "Thinking" }: ThinkingBubbleProps) {
  if (!visible) return null

  return (
    <div
      aria-label={label}
      aria-live="polite"
      className="mt-7 flex max-w-3xl items-center gap-2 rounded-2xl rounded-bl-md border border-charcoal-subtle-border bg-charcoal-surface px-4 py-3 text-sm text-marble-dim"
      role="status"
    >
      <LoaderCircle aria-hidden="true" className="animate-spin text-warm-accent" size={14} />
      <span>{label}…</span>
    </div>
  )
}
