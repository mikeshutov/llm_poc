import type { EvidenceCard as EvidenceCardData } from "../../../types/domain"
import { Card } from "../../../components/card/card"
import { resolveApiResourceUrl } from "../../../api"

export function EvidenceCardGrid({ cards }: { cards: EvidenceCardData[] }) {
  if (!cards.length) return null
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      {cards.map((card) => (
        <Card as="article" key={card.id} className="overflow-hidden">
          <>
            {card.imageUrl && (
              <img src={resolveApiResourceUrl(card.imageUrl)} alt="" className="h-32 w-full object-cover" />
            )}
          </>
          <div className="p-3">
            {card.url ? (
              <a
                className="text-sm font-semibold text-marble underline"
                href={resolveApiResourceUrl(card.url)}
                target="_blank"
                rel="noreferrer"
              >
                {card.title}
              </a>
            ) : (
              <div className="text-sm font-semibold text-marble">{card.title}</div>
            )}
            <p className="mt-1 text-xs leading-5 text-marble-dim">{card.description}</p>
            <div className="mt-2 text-[11px] uppercase tracking-wide text-marble-muted">{card.source}</div>
          </div>
        </Card>
      ))}
    </div>
  )
}
