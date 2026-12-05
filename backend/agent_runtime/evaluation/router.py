from __future__ import annotations

from agent_runtime.constants import NodeName
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.evaluation_result import (
    TERMINAL_EVALUATION_STATUSES,
    EVALUATION_STATUS_SATISFIED,
    EVALUATION_STATUS_PARTIAL_BUT_SUFFICIENT,
)


def evaluator_router(state: AgentState) -> str:
    planner_state = state.node_states.planner
    evaluator_state = state.node_states.evaluator
    if not state.can_complete and evaluator_state.evaluation_status in {
        EVALUATION_STATUS_SATISFIED, EVALUATION_STATUS_PARTIAL_BUT_SUFFICIENT,
    }:
        if planner_state.plan_count < state.max_turns:
            return NodeName.PLANNER.value
    if planner_state.plan_count >= state.max_turns:
        return NodeName.SYNTHESIZE.value
    if evaluator_state.evaluation_status in TERMINAL_EVALUATION_STATUSES:
        return NodeName.SYNTHESIZE.value
    return NodeName.PLANNER.value
