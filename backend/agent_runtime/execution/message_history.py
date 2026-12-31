from __future__ import annotations

import json
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, ToolMessage

from common.constants import JSON_MODE
from agent_runtime.tool_payload import serialize_tool_payload
from agent_runtime.compaction import tool_result_for_prompt
from agent_runtime.models.agent_profile import AgentExecutionStrategy
from agent_runtime.models.agent_state import AgentState
from retrieval.evidence import ToolResult
from conversation.repository.repo_factory import get_message_repo
from capabilities.registry.constants import TOOL_NAME_LOOKUP_EVIDENCE
from capabilities.tools.memories.lookup_evidence import lookup_evidence


def _model_facing_tool_result(result: ToolResult) -> dict:
    """Serialize tool output for the model without execution identifiers."""
    # Project visibility before serialization so hidden evidence cannot re-enter the prompt.
    result = tool_result_for_prompt(result)
    payload = {
        "tool_name": result.tool_name,
        "iteration": result.iteration,
        "hypothesis": result.hypothesis,
        "result": serialize_tool_payload(result.result, max_bytes=12_000),
        "tool_metadata": result.tool_metadata.model_dump(mode=JSON_MODE, exclude_none=True),
        "evidence": [evidence.model_dump(mode=JSON_MODE) for evidence in result.evidence],
    }
    if result.state is not None:
        payload["state"] = result.state.model_dump(mode=JSON_MODE, exclude_none=True)
    return payload


def append_execution_messages(state: AgentState) -> None:
    """Append the latest plan's tool exchange to the agent's local history."""
    plan = state.node_states.planner.plan
    if plan is None:
        return

    results_by_step = {
        str(result.plan_step_id): result
        for result in state.gather_tool_results()
        if result.plan_step_id is not None
    }
    use_native_tool_args = state.agent_profile.execution_strategy == AgentExecutionStrategy.REACT
    for step in plan.steps:
        if not step.tool:
            continue
        capability_name = step.tool
        if use_native_tool_args:
            capability_args = step.args
        else:
            capability_args = {
                "parameters": step.args,
                "hypothesis": step.hypothesis,
                **step.metadata,
            }
        state.reasoner_message_history.append(
            AIMessage(
                content="",
                tool_calls=[{
                    "id": step.id,
                    "type": "tool_call",
                    "name": capability_name,
                    "args": capability_args,
                }],
            )
        )
        result = results_by_step.get(str(step.db_id))
        payload = (
            {"tool_name": capability_name, "status": "pending"}
            if result is None
            else _model_facing_tool_result(result)
        )
        state.reasoner_message_history.append(
            ToolMessage(
                id=str(result.tool_call_id or result.plan_step_id) if result is not None else None,
                content=json.dumps(payload, default=str),
                tool_call_id=step.id,
                name=capability_name,
            )
        )


def append_evidence_retrieval_message(state: AgentState, evidence_ids: list[str]) -> None:
    """Load inherited evidence as a synthetic evidence-retrieval tool exchange."""
    normalized_ids = list(dict.fromkeys(
        evidence_id.strip()
        for evidence_id in evidence_ids
        if isinstance(evidence_id, str) and evidence_id.strip()
    ))
    if not normalized_ids:
        return

    result = lookup_evidence.invoke({"evidence_ids": normalized_ids})
    if not result.evidence:
        return
    call_id = str(uuid4())
    result = result.model_copy(update={
        "tool_name": TOOL_NAME_LOOKUP_EVIDENCE,
        "tool_call_id": UUID(call_id),
    })
    state.direct_tool_results.append(result)
    state.reasoner_message_history.extend([
        AIMessage(
            content="",
            tool_calls=[{
                "id": call_id,
                "type": "tool_call",
                "name": TOOL_NAME_LOOKUP_EVIDENCE,
                "args": {"evidence_ids": normalized_ids},
            }],
        ),
        ToolMessage(
            content=json.dumps(_model_facing_tool_result(result), default=str),
            tool_call_id=call_id,
            name=TOOL_NAME_LOOKUP_EVIDENCE,
        ),
    ])


def sync_new_messages(state: AgentState) -> None:
    """Append messages persisted since the agent's last conversation cursor."""
    conversation_id = state.execution_context.conversation_id
    if not conversation_id:
        return

    new_messages = get_message_repo().list_messages_after_index(
        conversation_id=UUID(conversation_id),
        message_index=state.execution.message_cursor,
    )
    if not new_messages:
        return

    state.execution_context.conversation_context.messages.extend(new_messages)
    state.execution.message_cursor = new_messages[-1].message_index
