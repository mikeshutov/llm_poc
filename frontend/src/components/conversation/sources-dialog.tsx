import { Dialog } from "../ui/dialog"
import { cardClassName } from "../ui/card"
import { classNames } from "../../lib/utils"
import type { Source } from "../../types/domain"
import { resolveApiResourceUrl } from "../../api"

export function SourcesDialog({ sources, onClose }: { sources: Source[] | null; onClose: () => void }) {
  return (
    <Dialog open={sources !== null} title="Sources" onClose={onClose}>
      <div className="space-y-3">
        {sources?.map((source) => (
          <details className={classNames(cardClassName, "p-3")} key={source.sourceId}>
            {source.imageUrl && (
              <img
                src={resolveApiResourceUrl(source.imageUrl)}
                alt=""
                className="mb-3 h-32 w-full rounded-md object-cover"
              />
            )}
            <summary className="cursor-pointer text-sm font-semibold text-marble">{source.title}</summary>
            <p className="mt-2 text-sm leading-6 text-marble-dim">{source.excerpt ?? "No excerpt available."}</p>
            {source.url && (
              <a
                className="mt-2 block text-xs text-marble-muted underline hover:text-marble-bright"
                href={resolveApiResourceUrl(source.url)}
              >
                {source.url}
              </a>
            )}
          </details>
        ))}
      </div>
    </Dialog>
  )
}
