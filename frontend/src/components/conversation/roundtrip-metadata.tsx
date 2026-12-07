import { Tooltip } from "../ui/tooltip"

type RoundtripMetadataProps = {
  metadata?: {
    model?: string
    duration?: string
    inputTokens?: number
    cachedInputTokens?: number
    outputTokens?: number
    totalTokens?: number
    totalLatencyMs?: number
    estimatedCost?: string
  }
}

function formatNumber(value?: number) {
  return value === undefined ? null : value.toLocaleString()
}

export function RoundtripMetadata({ metadata }: RoundtripMetadataProps) {
  if (!metadata) return null

  const separator = " " + String.fromCharCode(183) + " "
  const tokenBreakdown = [
    metadata.inputTokens !== undefined ? `${formatNumber(metadata.inputTokens)} in` : null,
    metadata.outputTokens !== undefined ? `${formatNumber(metadata.outputTokens)} out` : null,
  ].filter(Boolean)
  const firstLine = [
    metadata.model,
    metadata.totalTokens !== undefined ? `${formatNumber(metadata.totalTokens)} tokens` : null,
  ].filter(Boolean)
  const secondLine = [
    metadata.duration ??
      (metadata.totalLatencyMs !== undefined ? `${(metadata.totalLatencyMs / 1000).toFixed(1)}s` : null),
    metadata.estimatedCost && metadata.estimatedCost !== "0" ? `$${metadata.estimatedCost}` : null,
  ].filter(Boolean)

  if (!firstLine.length && !secondLine.length) return null

  return (
    <span className="inline-flex flex-col gap-0.5 leading-4">
      {firstLine.length ? (
        <Tooltip content={tokenBreakdown.length ? tokenBreakdown.join(separator) : null}>
          <span>{firstLine.join(separator)}</span>
        </Tooltip>
      ) : null}
      {secondLine.length ? <span>{secondLine.join(separator)}</span> : null}
    </span>
  )
}
