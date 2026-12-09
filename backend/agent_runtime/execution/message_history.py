from __future__ import annotations

import json

from langchain_core.messages import AIMessage, ToolMessage

from agent_runtime.tool_payload import serialize_tool_payload
from agent_runtime.compaction import tool_result_for_prompt
from agent_runtime.models.agent_profile import AgentExecutionStrategy
from agent_runtime.models.agent_question import (
    AgentQuestionAnswer,
    QUESTION_TOOL_ANSWERED_STATUS,
    QUESTION_TOOL_NAME,
)
from agent_runtime.models.agent_state import AgentState
from agent_runtime.evidence_refs import project_evidence_refs, render_evidence_refs
from retrieval.evidence import ToolResult


def _model_facing_tool_result(result: ToolResult) -> dict:
    """Serialize tool output without exposing internal execution identifiers.

    Evidence UUIDs are projected to agent-local references when appended.
    Tool-call and plan-step IDs are transport/debugging identifiers and are
    deliberately kept out of the model-facing tool message.
    """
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
                    "args": render_evidence_refs(capability_args, state.evidence_refs),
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
                content=json.dumps(project_evidence_refs(payload, state.evidence_refs), default=str),
                tool_call_id=step.id,
                name=capability_name,
            )
        )


def replace_question_tool_response(state: AgentState, answers: list[AgentQuestionAnswer]) -> bool:
    """Replace the paused question tool result with its durable user answers."""
    payload = {
        "tool_name": QUESTION_TOOL_NAME,
        "status": QUESTION_TOOL_ANSWERED_STATUS,
        "questions": [answer.model_dump(mode="json") for answer in answers],
    }
    for index in range(len(state.reasoner_message_history) - 1, -1, -1):
        message = state.reasoner_message_history[index]
        if not isinstance(message, ToolMessage) or message.name != QUESTION_TOOL_NAME:
            continue
        state.reasoner_message_history[index] = message.model_copy(
            update={"content": json.dumps(payload, default=str)},
        )
        return True
    return False
