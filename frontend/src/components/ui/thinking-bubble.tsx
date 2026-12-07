import { LoaderCircle } from "lucide-react"
import { SpeakerHeading } from "./speaker-heading"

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
      className="mb-6 max-w-4xl rounded-2xl rounded-bl-md border border-charcoal-subtle-border bg-charcoal-surface px-4 py-3 text-sm text-marble-dim"
      role="status"
    >
      <SpeakerHeading>Assistant</SpeakerHeading>
      <div className="flex items-center gap-2">
        <LoaderCircle aria-hidden="true" className="animate-spin text-warm-accent" size={14} />
        <span>{label}…</span>
      </div>
    </div>
  )
}
