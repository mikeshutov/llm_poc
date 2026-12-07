type FieldProps = { label: string; children: React.ReactNode; hint?: string }

export function Field({ label, children, hint }: FieldProps) {
  return (
    <label className="block space-y-1.5">
      <span className="text-xs font-semibold text-marble-muted">{label}</span>
      {children}
      {hint && <span className="block text-xs text-marble-dim">{hint}</span>}
    </label>
  )
}

export const fieldClassName =
  "w-full rounded-md border border-charcoal-border bg-charcoal px-3 py-2 text-sm text-marble outline-none transition placeholder:text-marble-faint focus:border-marble-muted focus:ring-2 focus:ring-marble-muted/20"

export const selectClassName = `${fieldClassName} select-themed pr-3`
