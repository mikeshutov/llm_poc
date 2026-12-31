from pydantic import RootModel

from retrieval.evidence import EvidenceView


class RelevantEvidenceByTool(RootModel[dict[str, list[str]]]):
    """Evaluator-selected evidence IDs grouped by the tool that produced them."""

    @classmethod
    def empty(cls) -> "RelevantEvidenceByTool":
        return cls({})

    @classmethod
    def build(
        cls,
        relevant_evidence_ids: list[str],
        evidence_by_id: dict[str, EvidenceView],
    ) -> "RelevantEvidenceByTool":
        evidence_ids_by_tool: dict[str, list[str]] = {}
        seen_evidence_ids: set[str] = set()

        for evidence_id in relevant_evidence_ids:
            evidence_id = str(evidence_id)
            if evidence_id in seen_evidence_ids:
                continue
            seen_evidence_ids.add(evidence_id)
            evidence = evidence_by_id.get(evidence_id)
            tool_name = evidence.source.strip() if evidence is not None else ""
            if tool_name:
                evidence_ids_by_tool.setdefault(tool_name, []).append(evidence_id)

        return cls(evidence_ids_by_tool)
