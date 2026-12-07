import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"
import { resolveApiResourceUrl } from "../../api"
import { EVIDENCE_SOURCES, EVIDENCE_TYPES, RESULT_BLOCK_KIND } from "../../constants/domain-values"
import type { Evidence, EvidenceCard, ResultBlock } from "../../types/domain"
import { EvidenceCardGrid } from "./evidence-card"

export function AssistantResult({ blocks, content }: { blocks?: ResultBlock[]; content: string }) {
  const renderedBlocks = blocks?.length ? blocks : [{ id: "fallback", kind: RESULT_BLOCK_KIND.MARKDOWN, content }]
  return (
    <div className="space-y-4">
      {renderedBlocks.map((block) => (
        <ResultBlockView key={block.id} block={block} />
      ))}
    </div>
  )
}

function ResultBlockView({ block }: { block: ResultBlock }) {
  const evidence = block.evidence ?? []
  const special = evidence.filter((item) => isMagicCard(item) || isMeal(item) || isRuling(item))
  const cards = evidence
    .filter((item) => !isInlineEvidence(item) && !isMagicCard(item) && !isMeal(item) && !isRuling(item))
    .map(toEvidenceCard)
    .filter((item): item is EvidenceCard => item !== null)

  if (block.kind === RESULT_BLOCK_KIND.CARDS) return <EvidenceCardGrid cards={block.cards ?? cards} />
  if (block.kind === RESULT_BLOCK_KIND.TABLE) return <RulingsTable rows={block.rows ?? []} />
  if (block.kind === RESULT_BLOCK_KIND.STRUCTURED)
    return (
      <pre className="overflow-x-auto rounded-lg bg-marble-surface p-3 text-xs">
        {JSON.stringify(block.metadata ?? {}, null, 2)}
      </pre>
    )
  return (
    <>
      <div className="markdown-content max-w-none text-sm text-marble">
        <ReactMarkdown
          remarkPlugins={[remarkGfm]}
          urlTransform={(url) => resolveApiResourceUrl(url) ?? ""}
          components={{
            a: ({ href, children }) => (
              <a
                href={resolveApiResourceUrl(href)}
                target="_blank"
                rel="noreferrer"
                className="text-marble-muted underline hover:text-marble-bright"
              >
                {children}
              </a>
            ),
          }}
        >
          {block.content ?? ""}
        </ReactMarkdown>
      </div>
      {cards.length > 0 && (
        <div className="mt-4">
          <EvidenceCardGrid cards={cards} />
        </div>
      )}
      {special.some(isMeal) && <EvidenceCardGrid cards={special.filter(isMeal).map(toMealCard).filter(isCard)} />}
      {special.some(isMagicCard) && <MagicCardGrid cards={special.filter(isMagicCard)} />}
      {special.some(isRuling) && <RulingsTable rows={special.filter(isRuling).map(toRulingRow)} />}
    </>
  )
}

function isCard(value: EvidenceCard | null): value is EvidenceCard {
  return value !== null
}

function evidenceTitle(item: Evidence) {
  return stringValue(item.data.title) || item.summary || item.source || item.id
}

function evidenceUrl(item: Evidence) {
  const urls = Array.isArray(item.data.urls) ? item.data.urls : []
  const firstUrl = urls.find((value) => typeof value === "string" || (value && typeof value === "object"))
  if (typeof firstUrl === "string") return firstUrl
  if (firstUrl && typeof firstUrl === "object" && "url" in firstUrl) return stringValue(firstUrl.url)
  return stringValue(item.data.url)
}

function stringValue(value: unknown): string {
  return typeof value === "string" ? value.trim() : ""
}

function isInlineEvidence(item: Evidence) {
  return (
    (EVIDENCE_TYPES.INLINE as readonly string[]).includes(item.type) ||
    (EVIDENCE_SOURCES.INLINE as readonly string[]).includes(item.source)
  )
}

function isMagicCard(item: Evidence) {
  return (EVIDENCE_TYPES.MAGIC_CARD as readonly string[]).includes(item.type)
}

function isMeal(item: Evidence) {
  return (EVIDENCE_TYPES.MEAL as readonly string[]).includes(item.type)
}

function isRuling(item: Evidence) {
  return (EVIDENCE_TYPES.RULING as readonly string[]).includes(item.type)
}

function toEvidenceCard(item: Evidence): EvidenceCard | null {
  const title = evidenceTitle(item)
  const url = evidenceUrl(item)
  const imageUrl = stringValue(item.data.image_url)
  if (!url && !imageUrl) return null
  return { id: item.id, title, description: item.summary, source: item.source, url, imageUrl, kind: "generic" }
}

function toMealCard(item: Evidence): EvidenceCard | null {
  const card = toEvidenceCard(item)
  if (!card) return null
  const category = stringValue(item.metadata.category)
  const area = stringValue(item.metadata.area)
  return { ...card, description: [category, area].filter(Boolean).join(" | ") || card.description, kind: "meal" }
}

function toRulingRow(item: Evidence): Record<string, string> {
  return { Published: stringValue(item.data.published_at), Rule: item.summary }
}

function MagicCardGrid({ cards }: { cards: Evidence[] }) {
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      {cards.map((item) => {
        const card = toEvidenceCard(item)
        if (!card) return null
        const colors = Array.isArray(item.metadata.color_identity)
          ? item.metadata.color_identity.join(", ")
          : "Colorless"
        const typeLine = stringValue(item.metadata.type_line)
        const oracleText = stringValue(item.data.oracle_text)
        return (
          <article key={item.id} className="overflow-hidden rounded-xl border border-marble-border bg-marble-bright">
            {card.imageUrl && (
              <img src={resolveApiResourceUrl(card.imageUrl)} alt={card.title} className="w-full object-cover" />
            )}
            <div className="space-y-1 p-3 text-xs">
              <div className="font-semibold text-charcoal">{card.title}</div>
              <div className="text-marble-muted">
                CMC {stringValue(item.data.cmc) || "Unknown"} | {colors}
              </div>
              {typeLine && <div className="text-marble-muted">{typeLine}</div>}
              {oracleText && <p className="whitespace-pre-wrap text-marble-text">{oracleText}</p>}
              {card.url && (
                <a
                  className="text-marble-text underline hover:text-charcoal"
                  href={resolveApiResourceUrl(card.url)}
                  target="_blank"
                  rel="noreferrer"
                >
                  Open source
                </a>
              )}
            </div>
          </article>
        )
      })}
    </div>
  )
}

function RulingsTable({ rows }: { rows: NonNullable<ResultBlock["rows"]> }) {
  if (!rows.length) return null
  const columns = Object.keys(rows[0])
  return (
    <div className="overflow-x-auto rounded-lg border border-marble-border bg-marble-bright">
      <table className="w-full text-left text-xs">
        <thead className="bg-marble-surface">
          <tr>
            {columns.map((column) => (
              <th key={column} className="px-3 py-2 font-semibold">
                {column}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index} className="border-t border-marble-border-light">
              {columns.map((column) => (
                <td key={column} className="px-3 py-2 align-top">
                  {row[column]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
