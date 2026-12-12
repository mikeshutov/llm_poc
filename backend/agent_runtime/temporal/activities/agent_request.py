from temporalio import activity

from agent_runtime.service import run_request_orchestrator_for_query
from agent_runtime.temporal.models import (
    AgentRequestAgentResult,
    AgentRequestInput,
    AgentRequestResult,
    AgentRequestResultBlock,
    AgentRequestReference,
)
from agent_runtime.persistence.repository import AgentStateRepository
from personalization.profile.models import GeoMetadata
from uuid import UUID


@activity.defn(name="run_agent_request")
def run_agent_request(request: AgentRequestInput) -> AgentRequestReference:
    """Execute and persist one request using the existing synchronous service."""
    geometadata = (
        GeoMetadata.model_validate(request.geometadata)
        if request.geometadata is not None else None
    )
    request_options = dict(
        conversation_id=request.conversation_id,
        user_query=request.query,
        user_id=request.user_id,
        context_limit=request.context_limit,
        geometadata=geometadata,
    )
    if request.roundtrip_id is not None:
        request_options["roundtrip_id"] = request.roundtrip_id
    if request.allow_questions:
        request_options["allow_questions"] = True
    orchestrator_result, roundtrip = run_request_orchestrator_for_query(**request_options)
    state = AgentStateRepository().get_state(roundtrip_id=UUID(str(roundtrip.id)))
    execution_id = state["id"] if state else None
    if execution_id is None:
        raise RuntimeError(f"Agent state was not persisted for roundtrip {roundtrip.id}")
    return AgentRequestReference(
        conversation_id=str(roundtrip.conversation_id),
        roundtrip_id=str(roundtrip.id),
        execution_id=str(execution_id),
        result=AgentRequestResult(
            agent_result=AgentRequestAgentResult(
                tool_call_ids=[str(value) for value in orchestrator_result.agent_result.tool_call_ids],
                relevant_evidence_ids=[
                    str(value) for value in orchestrator_result.agent_result.relevant_evidence_ids
                ],
                answer_status=orchestrator_result.agent_result.answer_status.value,
                execution_status=orchestrator_result.agent_result.execution_status.value,
            ),
            result_blocks=[
                AgentRequestResultBlock(
                    content=block.content,
                    evidence_ids=list(block.evidence_ids),
                )
                for block in orchestrator_result.result_blocks
            ],
            answer=list(orchestrator_result.answer),
            next_question=orchestrator_result.next_question,
            roundtrip_summary=orchestrator_result.roundtrip_summary,
            roundtrip_latency_ms=orchestrator_result.roundtrip_latency_ms,
        ),
    )
