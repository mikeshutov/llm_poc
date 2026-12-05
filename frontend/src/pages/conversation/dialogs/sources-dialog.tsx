import { Dialog } from "../../../components/ui/dialog"
import { cardClassName } from "../../../components/card/card"
import { classNames } from "../../../lib/utils"
import type { Source } from "../../../types/domain"

export function SourcesDialog({ sources, onClose }: { sources: Source[] | null; onClose: () => void }) {
  return (
    <Dialog open={sources !== null} title="Sources" onClose={onClose}>
      <div className="space-y-3">
        {sources?.map((source) => (
          <details className={classNames(cardClassName, "p-3")} key={source.sourceId}>
            <summary className="cursor-pointer text-sm font-semibold text-[#f4f1e9]">{source.title}</summary>
            <p className="mt-2 text-sm leading-6 text-[#aaa79e]">{source.excerpt ?? "No excerpt available."}</p>
            {source.url && (
              <a className="mt-2 block text-xs text-[#d8d3c7] underline" href={source.url}>
                {source.url}
              </a>
            )}
          </details>
        ))}
      </div>
    </Dialog>
  )
}
