import asyncio
from uuid import UUID, uuid4

from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus, AgentResult
from agent_runtime.models.orchestrator_result import OrchestratorResult
from agent_runtime.models.synthesized_result import SynthesisResultBlock
from agent_runtime.temporal.constants import AGENT_REQUEST_WORKFLOW_ID_FORMAT
from agent_runtime.temporal.models import AgentRequestInput, AgentRequestReference
from agent_runtime.temporal.workflows.agent_request import AgentRequestWorkflow
from conversation.models.roundtrips import ConversationRoundtrip
from conversation.repository.repo_factory import get_conversation_repo
from temporal.client import TemporalClient


async def execute_agent_request(request: AgentRequestInput) -> AgentRequestReference:
    client = await TemporalClient.connect()
    return await client.execute_workflow(
        AgentRequestWorkflow.run,
        request,
        workflow_id=AGENT_REQUEST_WORKFLOW_ID_FORMAT.format(
            user_id=request.user_id,
            conversation_id=request.conversation_id,
            request_id=uuid4().hex,
        ),
    )


async def start_agent_request(request: AgentRequestInput) -> str:
    client = await TemporalClient.connect()
    handle = await client.start_workflow(
        AgentRequestWorkflow.run,
        request,
        workflow_id=AGENT_REQUEST_WORKFLOW_ID_FORMAT.format(
            user_id=request.user_id,
            conversation_id=request.conversation_id,
            request_id=uuid4().hex,
        ),
    )
    return handle.id


def _build_orchestrator_result(reference: AgentRequestReference) -> OrchestratorResult:
    if reference.result is None:
        raise RuntimeError(f"Temporal request returned no result for roundtrip {reference.roundtrip_id}")
    payload = reference.result
    agent_result = payload.agent_result
    return OrchestratorResult(
        agent_result=AgentResult(
            tool_call_ids=[UUID(value) for value in agent_result.tool_call_ids],
            relevant_evidence_ids=[UUID(value) for value in agent_result.relevant_evidence_ids],
            answer_status=AnswerStatus(agent_result.answer_status),
            execution_status=ExecutionStatus(agent_result.execution_status),
        ),
        result_blocks=[
            SynthesisResultBlock(content=block.content, evidence_ids=list(block.evidence_ids))
            for block in payload.result_blocks
        ],
        answer=list(payload.answer),
        next_question=payload.next_question,
        roundtrip_summary=payload.roundtrip_summary,
        roundtrip_latency_ms=payload.roundtrip_latency_ms,
    )


def run_request_orchestrator_for_query_temporal(
    conversation_id: str,
    user_query: str,
    user_id: str | None = None,
    context_limit: int = 5,
    geometadata: dict | None = None,
    allow_questions: bool = False,
) -> tuple[OrchestratorResult, ConversationRoundtrip]:
    reference = asyncio.run(execute_agent_request(AgentRequestInput(
        conversation_id=conversation_id,
        user_id=user_id or "",
        query=user_query,
        context_limit=context_limit,
        geometadata=geometadata,
        allow_questions=allow_questions,
    )))
    roundtrip = get_conversation_repo().get_roundtrip(UUID(reference.roundtrip_id))
    if roundtrip is None:
        raise RuntimeError(f"Temporal request returned missing roundtrip {reference.roundtrip_id}")
    return _build_orchestrator_result(reference), roundtrip
