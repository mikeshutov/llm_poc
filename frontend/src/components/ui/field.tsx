type FieldProps = { label: string; children: React.ReactNode; hint?: string }

export function Field({ label, children, hint }: FieldProps) {
  return (
    <label className="block space-y-1.5">
      <span className="text-xs font-semibold text-[#d8d3c7]">{label}</span>
      {children}
      {hint && <span className="block text-xs text-[#aaa79e]">{hint}</span>}
    </label>
  )
}

export const fieldClassName =
  "w-full rounded-md border border-[#4a4741] bg-[#292927] px-3 py-2 text-sm text-[#f4f1e9] outline-none transition placeholder:text-[#77736b] focus:border-[#d8d3c7] focus:ring-2 focus:ring-[#d8d3c7]/20"
