import { classNames } from "../../lib/utils"

type TabsProps = { tabs: string[]; active: string; onChange: (tab: string) => void }

export function Tabs({ tabs, active, onChange }: TabsProps) {
  return (
    <div className="mb-5 flex gap-1 border-b border-[#4a4741]">
      {tabs.map((tab) => (
        <button
          key={tab}
          className={classNames(
            "border-b-2 px-3 py-2 text-sm",
            active === tab
              ? "border-[#d8d3c7] font-semibold text-[#f4f1e9]"
              : "border-transparent text-[#aaa79e] hover:text-[#f4f1e9]",
          )}
          onClick={() => onChange(tab)}
        >
          {tab}
        </button>
      ))}
    </div>
  )
}
