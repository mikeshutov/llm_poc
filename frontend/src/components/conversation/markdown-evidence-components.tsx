import type { ComponentType } from "react"
import { useEvidenceQuery } from "../../queries/evidence-queries"
import { resolveApiResourceUrl } from "../../api"
import type { Evidence } from "../../types/domain"

export type EvidenceMarkdownComponentProps = {
  evidence: Evidence[]
  evidenceIds: string[]
}

type MarkdownPart =
  { kind: "text"; value: string } | { kind: "component"; name: string; evidenceIds: string[]; source: string }

const MARKDOWN_COMPONENTS: Record<string, ComponentType<EvidenceMarkdownComponentProps>> = {
  cards: EvidenceCards,
}
const DIRECTIVE_PATTERN = /:([a-z][a-z0-9-]*)\[([^\]]+)\]/gi

export function parseMarkdownComponents(content: string): MarkdownPart[] {
  const parts: MarkdownPart[] = []
  let cursor = 0
  let match: RegExpExecArray | null
  while ((match = DIRECTIVE_PATTERN.exec(content)) !== null) {
    const name = match[1].toLowerCase()
    const evidenceIds = [
      ...new Set(
        match[2]
          .split(",")
          .map((id) => id.trim())
          .filter(Boolean),
      ),
    ]
    if (!MARKDOWN_COMPONENTS[name] || !evidenceIds.length) continue
    if (match.index > cursor) parts.push({ kind: "text", value: content.slice(cursor, match.index) })
    parts.push({ kind: "component", name, evidenceIds, source: match[0] })
    cursor = match.index + match[0].length
  }
  if (cursor < content.length) parts.push({ kind: "text", value: content.slice(cursor) })
  if (!parts.length) return [{ kind: "text", value: content }]
  return parts
}

export function EvidenceMarkdownComponent({
  name,
  evidenceIds,
  source,
}: {
  name: string
  evidenceIds: string[]
  source: string
}) {
  const query = useEvidenceQuery(evidenceIds)
  if (query.isLoading) return <span className="text-marble-muted">{source} (loading…)</span>
  if (query.isError) return <span>{source}</span>

  const evidence = query.data ?? []
  const foundIds = new Set(evidence.map((item) => item.id))
  const missing = evidenceIds.filter((id) => !foundIds.has(id))
  if (!evidence.length) return <span>{source}</span>

  const Renderer = MARKDOWN_COMPONENTS[name]
  return (
    <div className="my-3">
      <Renderer evidence={evidence} evidenceIds={evidenceIds} />
      {missing.length > 0 && (
        <div className="mt-1 text-xs text-marble-muted">Unavailable evidence: {missing.join(", ")}</div>
      )}
    </div>
  )
}

function EvidenceCards({ evidence }: EvidenceMarkdownComponentProps) {
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      {evidence.map((item) => {
        const title = stringValue(item.data.title) || item.summary || item.source || item.id
        const imageUrl = stringValue(item.data.image_url)
        const url = evidenceUrl(item)
        const oracleText = stringValue(item.data.oracle_text)
        return (
          <article key={item.id} className="overflow-hidden rounded-xl border border-marble-border bg-marble-bright">
            {imageUrl && <img src={resolveApiResourceUrl(imageUrl)} alt={title} className="w-full object-cover" />}
            <div className="space-y-1 p-3 text-xs">
              <div className="font-semibold text-charcoal">{title}</div>
              {item.summary && <p className="text-marble-text">{item.summary}</p>}
              {oracleText && <p className="whitespace-pre-wrap text-marble-text">{oracleText}</p>}
              {url && (
                <a
                  className="text-marble-text underline hover:text-charcoal"
                  href={resolveApiResourceUrl(url)}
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
