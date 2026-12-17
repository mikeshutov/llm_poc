from __future__ import annotations

from langchain_core.tools import tool

from capabilities.registry.constants import TOOL_NAME_UPDATE_AGENT_STATE
from agent_runtime.models.agent_state_update import AgentStateUpdate


@tool(TOOL_NAME_UPDATE_AGENT_STATE, args_schema=AgentStateUpdate, description=(
    "Update your private agent state after at least two completed tool calls. "
    "Use scratchpad_append or replacements for durable working notes, checkpoint_note "
    "for progress, retain_evidence_ids before releasing results, release_tool_call_ids "
    "to remove completed tool results from active context, compact to release all "
    "eligible results, and task_completed only when the task is complete."
))
def update_agent_state(
    scratchpad_append: str | None = None,
    scratchpad_replacements: list[dict] | None = None,
    release_tool_call_ids: list[str] | None = None,
    retain_evidence_ids: list[str] | None = None,
    checkpoint_note: str | None = None,
    task_completed: bool = False,
    compact: bool = False,
):
    from agent_runtime.context import current_agent_state

    state = current_agent_state.get()
    if state is None:
        raise RuntimeError("No active agent state")
    update = AgentStateUpdate.model_validate({
        "scratchpad_append": scratchpad_append,
        "scratchpad_replacements": scratchpad_replacements or [],
        "release_tool_call_ids": release_tool_call_ids or [],
        "retain_evidence_ids": retain_evidence_ids or [],
        "checkpoint_note": checkpoint_note,
        "task_completed": task_completed,
        "compact": compact,
    })
    if state.completed_tool_call_count - state.state_update_tool_call_cursor <= 1:
        raise ValueError("update_agent_state is available only after two new completed tool calls")

    original = state.model_snapshot()
    try:
        errors = state.apply_state_update(update)
        if state.execution.revision:
            state.save_state()
    except Exception:
        state.restore_model_snapshot(original)
        raise
    return {
        "status": "updated",
        "state_update_tool_call_cursor": state.state_update_tool_call_cursor,
        "errors": errors,
    }
