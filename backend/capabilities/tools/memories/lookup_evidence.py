from __future__ import annotations

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from retrieval.evidence import EvidenceView, ToolResult
from agent_runtime.context import current_agent_state
from capabilities.registry.constants import TOOL_NAME_LOOKUP_EVIDENCE
from capabilities.registry.repository.evidence_repository import EvidenceRepository


class LookupEvidenceArgs(BaseModel):
    evidence_ids: list[str] = Field(
        ...,
        min_length=1,
        description="Evidence references shown in context to retrieve. Provide all needed references in one array.",
    )


class EvidenceLookupResult(BaseModel):
    evidence: list[EvidenceView] = Field(default_factory=list)


@tool(
    TOOL_NAME_LOOKUP_EVIDENCE,
    args_schema=LookupEvidenceArgs,
    description="""
Retrieve full evidence records.


""",
)
def lookup_evidence(evidence_ids: list[str]) -> ToolResult:
    normalized_ids = list(
        dict.fromkeys(
            evidence_id.strip()
            for evidence_id in evidence_ids
            if isinstance(evidence_id, str) and evidence_id.strip()
        )
    )
    active_state = current_agent_state.get()
    if active_state is None:
        raise ValueError("An active agent context is required for evidence lookup")
    active_user_id = active_state.execution_context.user_profile.user_id
    evidence_by_id = EvidenceRepository().get_by_ids(
        normalized_ids,
        user_id=active_user_id,
    )
    evidence = [evidence_by_id[evidence_id] for evidence_id in normalized_ids if evidence_id in evidence_by_id]
    return ToolResult(
        result=EvidenceLookupResult(
            evidence=evidence,
        ),
        evidence=evidence,
    )
