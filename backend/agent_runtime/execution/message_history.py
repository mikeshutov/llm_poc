from __future__ import annotations

import json
from dataclasses import replace
from uuid import UUID

from langchain_core.messages import AIMessage, ToolMessage

from agent_runtime.tool_payload import serialize_tool_payload
from agent_runtime.compaction import tool_result_for_prompt
from agent_runtime.models.agent_profile import AgentExecutionStrategy
from agent_runtime.models.agent_state import AgentState
from retrieval.evidence import ToolResult
from common.config import ROLE_USER
from conversation.repository.repo_factory import get_message_repo


def _model_facing_tool_result(result: ToolResult) -> dict:
    """Serialize tool output for the model without execution identifiers."""
    # Project visibility before serialization so hidden evidence cannot re-enter the prompt.
    result = tool_result_for_prompt(result)
    payload = {
        "tool_name": result.tool_name,
        "iteration": result.iteration,
        "hypothesis": result.hypothesis,
        "result": serialize_tool_payload(result.result, max_bytes=12_000),
        "tool_metadata": result.tool_metadata.model_dump(mode="json", exclude_none=True),
        "evidence": [evidence.model_dump(mode="json") for evidence in result.evidence],
    }
    if result.state is not None:
        payload["state"] = result.state.model_dump(mode="json", exclude_none=True)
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


def sync_new_user_messages(state: AgentState) -> None:
    """Append newly persisted user messages to the active agent context once."""
    roundtrip_id = state.execution_context.roundtrip_id
    if not roundtrip_id:
        return

    messages = get_message_repo().list_messages(
        roundtrip_id=UUID(roundtrip_id),
        include_internal=False,
        exclude_subagents=True,
        role=ROLE_USER,
    )
    if not messages:
        return

    existing_ids = {message.id for message in state.execution_context.conversation_context.messages}
    new_messages = [
        replace(message, embedding=None)
        for message in messages
        if message.id not in existing_ids
    ]
    state.execution_context.conversation_context.messages.extend(new_messages)
    state.execution_context.conversation_context.messages.sort(key=lambda message: message.message_index)
    latest_user_message = max(messages, key=lambda message: (message.message_index, message.sequence))
    state.inputs.task = latest_user_message.content
    state.execution.message_cursor = max(
        state.execution.message_cursor,
        max(message.message_index for message in messages),
    )
