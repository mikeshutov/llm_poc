from __future__ import annotations

from agent_runtime.constants import NodeName
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.evaluation_result import (
    TERMINAL_EVALUATION_STATUSES,
)


def evaluator_router(state: AgentState) -> str:
    planner_state = state.node_states.planner
    evaluator_state = state.node_states.evaluator
    if planner_state.plan_count >= state.max_turns:
        return NodeName.SYNTHESIZE.value
    if evaluator_state.evaluation_status in TERMINAL_EVALUATION_STATUSES:
        # A terminal evaluator result is the end of the plan/execute loop.
        # Checkpoint completion still controls the persisted completion state,
        # but an agent that has already satisfied the task must not be sent
        # back to the planner solely because it did not save a checkpoint.
        return NodeName.SYNTHESIZE.value
    return NodeName.PLANNER.value
