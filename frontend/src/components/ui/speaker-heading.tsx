import type { ReactNode } from "react"

type SpeakerHeadingProps = {
  children: ReactNode
  timestamp?: string
}

export function SpeakerHeading({ children, timestamp }: SpeakerHeadingProps) {
  return (
    <div className="mb-2 flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.14em] text-marble-dim">
      <span>{children}</span>
      {timestamp && <span className="font-normal normal-case tracking-normal text-marble-faint">{timestamp}</span>}
    </div>
  )
}
