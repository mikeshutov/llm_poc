import { classNames } from "../../lib/utils"

type TabsProps = { tabs: string[]; active: string; onChange: (tab: string) => void }

export function Tabs({ tabs, active, onChange }: TabsProps) {
  return (
    <div className="mb-5 flex gap-1 border-b border-charcoal-border">
      {tabs.map((tab) => (
        <button
          key={tab}
          className={classNames(
            "border-b-2 px-3 py-2 text-sm",
            active === tab
              ? "border-marble-muted font-semibold text-marble"
              : "border-transparent text-marble-dim hover:text-marble",
          )}
          onClick={() => onChange(tab)}
        >
          {tab}
        </button>
      ))}
    </div>
  )
}
