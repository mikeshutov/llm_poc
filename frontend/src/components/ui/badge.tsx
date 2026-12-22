import type { ReactNode } from "react"

type BadgeProps = {
  children: ReactNode
  variant?: "accent" | "neutral"
}

const variants = {
  accent: "border-amber-300 bg-amber-400/30 text-amber-200 shadow-sm shadow-amber-400/25",
  neutral: "border-marble-border bg-marble-raised text-marble-dim",
}

export function Badge({ children, variant = "neutral" }: BadgeProps) {
  return (
    <span
      className={`inline-flex items-center rounded-full border px-1.5 py-0 text-[10px] font-semibold normal-case tracking-normal ${variants[variant]}`}
    >
      {children}
    </span>
  )
}
