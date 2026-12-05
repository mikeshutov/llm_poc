import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"
import type { ResultBlock } from "../../types/domain"
import { EvidenceCardGrid } from "./cards/evidence-card"

export function AssistantResult({ blocks, content }: { blocks?: ResultBlock[]; content: string }) {
  const renderedBlocks = blocks?.length ? blocks : [{ id: "fallback", kind: "markdown" as const, content }]
  return (
    <div className="space-y-4">
      {renderedBlocks.map((block) => (
        <ResultBlockView key={block.id} block={block} />
      ))}
    </div>
  )
}

function ResultBlockView({ block }: { block: ResultBlock }) {
  if (block.kind === "cards") return <EvidenceCardGrid cards={block.cards ?? []} />
  if (block.kind === "table") return <RulingsTable rows={block.rows ?? []} />
  if (block.kind === "structured")
    return (
      <pre className="overflow-x-auto rounded-lg bg-[#ece8df] p-3 text-xs">
        {JSON.stringify(block.metadata ?? {}, null, 2)}
      </pre>
    )
  return (
    <div className="prose prose-sm max-w-none prose-headings:text-[#292927] prose-p:text-[#44413b] prose-a:text-[#6b4f35]">
      <ReactMarkdown remarkPlugins={[remarkGfm]}>{block.content ?? ""}</ReactMarkdown>
    </div>
  )
}

function RulingsTable({ rows }: { rows: NonNullable<ResultBlock["rows"]> }) {
  if (!rows.length) return null
  const columns = Object.keys(rows[0])
  return (
    <div className="overflow-x-auto rounded-lg border border-[#d9d5cc] bg-white">
      <table className="w-full text-left text-xs">
        <thead className="bg-[#ece8df]">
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
            <tr key={index} className="border-t border-[#eeeae2]">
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
