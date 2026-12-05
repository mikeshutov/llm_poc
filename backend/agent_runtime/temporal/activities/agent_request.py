from temporalio import activity

from agent_runtime.service import run_request_orchestrator_for_query
from agent_runtime.temporal.models import AgentRequestInput, AgentRequestReference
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
    _, roundtrip = run_request_orchestrator_for_query(
        conversation_id=request.conversation_id,
        user_query=request.query,
        user_id=request.user_id,
        context_limit=request.context_limit,
        geometadata=geometadata,
    )
    execution_id = AgentStateRepository().get_main_state_id(UUID(str(roundtrip.id)))
    if execution_id is None:
        raise RuntimeError(f"Agent state was not persisted for roundtrip {roundtrip.id}")
    return AgentRequestReference(
        conversation_id=str(roundtrip.conversation_id),
        roundtrip_id=str(roundtrip.id),
        execution_id=str(execution_id),
    )
