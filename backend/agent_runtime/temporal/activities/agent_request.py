from temporalio import activity

from agent_runtime.service import run_request_orchestrator_for_query
from agent_runtime.temporal.models import AgentRequestInput, AgentRequestReference
from personalization.profile.models import GeoMetadata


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
    return AgentRequestReference(
        conversation_id=str(roundtrip.conversation_id),
        roundtrip_id=str(roundtrip.id),
    )
