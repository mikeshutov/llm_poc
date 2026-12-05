import asyncio
from typing import Any
from uuid import UUID, uuid4

from temporalio.client import Client

from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus, AgentResult
from agent_runtime.models.orchestrator_result import OrchestratorResult
from agent_runtime.models.synthesized_result import SynthesisResultBlock
from agent_runtime.temporal.models import AgentRequestInput, AgentRequestReference
from agent_runtime.temporal.workflows.agent_request import AgentRequestWorkflow
from conversation.models.conversation_models import ConversationRoundtrip
from conversation.repository.repo_factory import get_conversation_repo
from temporal.configs.settings import load_settings


async def connect_temporal() -> Client:
    settings = load_settings()
    return await Client.connect(settings.address, namespace=settings.namespace)


async def start_agent_request(
    request: AgentRequestInput,
    *,
    workflow_id: str | None = None,
):
    client = await connect_temporal()
    settings = load_settings()
    return await client.start_workflow(
        AgentRequestWorkflow.run,
        request,
        id=workflow_id or f"agent-request-{uuid4().hex}",
        task_queue=settings.task_queue,
    )


async def wait_for_workflow(handle) -> AgentRequestReference:
    return await handle.result()


async def execute_agent_request(request: AgentRequestInput) -> AgentRequestReference:
    return await wait_for_workflow(await start_agent_request(request))


async def get_workflow_handle(workflow_id: str, *, run_id: str | None = None):
    client = await connect_temporal()
    return client.get_workflow_handle(workflow_id, run_id=run_id)


async def cancel_workflow(
    workflow_id: str,
    *,
    run_id: str | None = None,
    reason: str = "Cancelled by client",
) -> None:
    handle = await get_workflow_handle(workflow_id, run_id=run_id)
    await handle.cancel(reason=reason)


async def terminate_workflow(
    workflow_id: str,
    *,
    run_id: str | None = None,
    reason: str = "Terminated by client",
) -> None:
    handle = await get_workflow_handle(workflow_id, run_id=run_id)
    await handle.terminate(reason=reason)


async def signal_workflow(
    workflow_id: str,
    signal_name: str,
    *args: Any,
    run_id: str | None = None,
) -> None:
    handle = await get_workflow_handle(workflow_id, run_id=run_id)
    await handle.signal(signal_name, *args)


async def query_workflow(
    workflow_id: str,
    query_name: str,
    *args: Any,
    run_id: str | None = None,
) -> Any:
    handle = await get_workflow_handle(workflow_id, run_id=run_id)
    return await handle.query(query_name, *args)


def _build_orchestrator_result(payload: dict) -> OrchestratorResult:
    agent_result = payload.get("agent_result", {})
    return OrchestratorResult(
        agent_result=AgentResult(
            tool_call_ids=[UUID(value) for value in agent_result.get("tool_call_ids", [])],
            relevant_evidence_ids=[UUID(value) for value in agent_result.get("relevant_evidence_ids", [])],
            answer_status=AnswerStatus(agent_result.get("answer_status", AnswerStatus.PENDING.value)),
            execution_status=ExecutionStatus(agent_result.get("execution_status", ExecutionStatus.PENDING.value)),
        ),
        result_blocks=[SynthesisResultBlock.model_validate(block) for block in payload.get("result_blocks", [])],
        answer=list(payload.get("answer", [])),
        next_question=payload.get("next_question", ""),
        roundtrip_summary=payload.get("roundtrip_summary", ""),
        roundtrip_latency_ms=payload.get("roundtrip_latency_ms"),
    )


def run_request_orchestrator_for_query_temporal(
    conversation_id: str,
    user_query: str,
    user_id: str | None = None,
    context_limit: int = 5,
    geometadata: dict | None = None,
) -> tuple[OrchestratorResult, ConversationRoundtrip]:
    reference = asyncio.run(execute_agent_request(AgentRequestInput(
        conversation_id=conversation_id,
        user_id=user_id or "",
        query=user_query,
        context_limit=context_limit,
        geometadata=geometadata,
    )))
    roundtrip = get_conversation_repo().get_roundtrip(UUID(reference.roundtrip_id))
    if roundtrip is None:
        raise RuntimeError(f"Temporal request returned missing roundtrip {reference.roundtrip_id}")
    if reference.result is None:
        raise RuntimeError(f"Temporal request returned no result for roundtrip {reference.roundtrip_id}")
    return _build_orchestrator_result(reference.result), roundtrip
