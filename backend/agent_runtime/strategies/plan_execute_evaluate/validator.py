from __future__ import annotations

from agent_runtime.constants import NodeName
from agent_runtime.models.agent_state import AgentState


def validator(state: AgentState) -> str:
    planner_state = state.node_states.planner
    if planner_state.plan is None:
        return NodeName.EVALUATOR.value
    plan = planner_state.plan
    if len(plan.steps) == 0:
        return NodeName.EVALUATOR.value
    # A newly generated executable plan must run before any stale evaluator
    # state is considered.
    return NodeName.EXECUTOR.value
