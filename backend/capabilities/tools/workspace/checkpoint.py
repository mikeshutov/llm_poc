from __future__ import annotations

from langchain_core.tools import tool

from agent_runtime.context import current_agent_state
from agent_runtime.models.agent_checkpoint import Checkpoint, AgentToolResult, RelevantEvidence
from capabilities.registry.constants import TOOL_NAME_ADD_CHECKPOINT
from conversation.models.messages import ConversationMessageKind
from retrieval.evidence import ToolResult


@tool(TOOL_NAME_ADD_CHECKPOINT, args_schema=Checkpoint, description=(
    "Record a checkpoint in your agent state. Provide relevant_evidence across all results reviewed since the last checkpoint. "
    "Each entry has id and relevance: a short source-grounded finding, useful figures with units, or a remaining gap. "
    "Use evidence references as shown in context; the runtime resolves them to canonical IDs and generates the summary and count. "
    "Use note for a progress update or decision without evidence. "
    "Checkpoint calls and results remain in history. A successful checkpoint hides unselected evidence from previously viewed results since the last checkpoint; an empty selection hides all evidence in that interval. "
    "Checkpoint acknowledgments do not require another checkpoint. "
    "Set task_completed=true on your final checkpoint, as the only tool call in its batch."
))
def add_checkpoint(
    relevant_evidence: list[RelevantEvidence] | None = None, note: str | None = None, task_completed: bool = False,
) -> ToolResult:
    entry = Checkpoint(
        relevant_evidence=relevant_evidence or [],
        note=note, task_completed=task_completed,
    )
    state = current_agent_state.get()
    if state is None:
        raise ValueError("Checkpoints require an active agent run.")
    plan = state.node_states.planner.plan
    if task_completed and plan is not None and len(plan.steps) != 1:
        raise ValueError("A completion checkpoint must run alone; review the other tool results first.")
    results = state.gather_tool_results()
    available_ids = set(state.inputs.evidence_ids) | {item.id for item in state.checkpoints.relevant_evidence}
    for message in state.execution_context.conversation_context.messages:
        if message.kind == ConversationMessageKind.TOOL_RESULT:
            available_ids.update(
                item["id"] for item in message.payload.get("evidence", [])
                if isinstance(item, dict) and item.get("id")
            )
    for result in results:
        available_ids.update(item.id for item in result.evidence)
        if isinstance(result.result, dict) and (
            result.tool_name == TOOL_NAME_ADD_CHECKPOINT
            or AgentToolResult.model_fields.keys() <= result.result.keys()
        ):
            available_ids.update(item["id"] for item in result.result.get("relevant_evidence", []))
    selected_ids = [item.id for item in entry.relevant_evidence]
    unknown_ids = set(selected_ids) - available_ids
    if unknown_ids:
        raise ValueError(f"Unknown evidence IDs for this agent: {', '.join(sorted(unknown_ids))}")
    state.filter_checkpoint_evidence(selected_ids)
    state.checkpoints.entries.append(entry)
    if state.execution.revision:
        state.save_state()
    return ToolResult(result={
        "checkpoint": entry.checkpoint,
        "relevant_evidence": [item.model_dump(mode="json") for item in entry.relevant_evidence],
        "relevant_evidence_count": entry.relevant_evidence_count,
        "task_completed": task_completed,
    })
