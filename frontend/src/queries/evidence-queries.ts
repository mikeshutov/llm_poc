import { useQuery } from "@tanstack/react-query"
import { evidenceApi } from "../api"

export function useEvidenceQuery(ids: string[]) {
  const normalizedIds = [...new Set(ids.map((id) => id.trim()).filter(Boolean))]
  return useQuery({
    queryKey: ["evidence", [...normalizedIds].sort()] as const,
    queryFn: () => evidenceApi.get(normalizedIds),
    enabled: normalizedIds.length > 0,
    staleTime: 5 * 60_000,
  })
}
