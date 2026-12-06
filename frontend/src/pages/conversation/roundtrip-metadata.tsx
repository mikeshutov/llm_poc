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

  const firstLine = [
    metadata.model,
    metadata.totalTokens !== undefined ? `${formatNumber(metadata.totalTokens)} tokens` : null,
  ].filter(Boolean)
  const secondLine = [
    metadata.inputTokens !== undefined ? `${formatNumber(metadata.inputTokens)} in` : null,
    metadata.outputTokens !== undefined ? `${formatNumber(metadata.outputTokens)} out` : null,
    metadata.duration ??
      (metadata.totalLatencyMs !== undefined ? `${(metadata.totalLatencyMs / 1000).toFixed(1)}s` : null),
    metadata.estimatedCost && metadata.estimatedCost !== "0" ? `$${metadata.estimatedCost}` : null,
  ].filter(Boolean)

  if (!firstLine.length && !secondLine.length) return null

  return (
    <span className="inline-flex flex-col gap-0.5 leading-4">
      {firstLine.length ? <span>{firstLine.join(" · ")}</span> : null}
      {secondLine.length ? <span>{secondLine.join(" · ")}</span> : null}
    </span>
  )
}
