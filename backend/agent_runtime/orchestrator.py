from __future__ import annotations

from langgraph.graph import END, StateGraph
from langsmith import traceable
from common.logging import compact_trace_inputs, compact_trace_outputs

from agent_runtime.constants import (
    ENRICH_STATE_EDGE,
    NodeName,
)
from agent_runtime.models.orchestrator_graph_state import OrchestratorGraphState
from agent_runtime.models.main_state import MainState
from agent_runtime.models.agent_profile import AgentName
from agent_runtime.context import bind_agent_context
from agents.main.request import initialize_request_agent_state
from agent_runtime.models.orchestrator_result import OrchestratorResult
from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus
from agent_runtime.persistence.errors import AgentStatePersistenceError
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus, ProgressPhase
from agents.main.orchestration import (
    enrich_state_node,
    run_main_request_strategy_node,
)


class OrchestratorGraph:
    def __init__(self) -> None:
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(OrchestratorGraphState)
        builder.add_node(ENRICH_STATE_EDGE, enrich_state_node)
        builder.add_node(NodeName.MAIN_REQUEST_STRATEGY.value, run_main_request_strategy_node)
        builder.set_entry_point(ENRICH_STATE_EDGE)
        builder.add_edge(ENRICH_STATE_EDGE, NodeName.MAIN_REQUEST_STRATEGY.value)
        builder.add_edge(NodeName.MAIN_REQUEST_STRATEGY.value, END)
        
        return builder.compile()

    def run(self, main_state: MainState) -> OrchestratorResult:
        final_state = self._graph.invoke(
            OrchestratorGraphState(main_state=main_state),
            config={"configurable": {"thread_id": main_state.execution_context.conversation_id or ""}},
        )
        if isinstance(final_state, OrchestratorGraphState):
            return final_state.main_state.result.copy()
        if isinstance(final_state, dict):
            return final_state["main_state"].result.copy()
        return final_state.main_state.result.copy()


_ORCHESTRATOR = OrchestratorGraph()


@traceable(
    name=AgentName.REQUEST_ORCHESTRATOR,
    process_inputs=compact_trace_inputs,
    process_outputs=compact_trace_outputs,
)
def run_agent(main_state: MainState) -> OrchestratorResult:
    state = initialize_request_agent_state(main_state)
    if state.revision:
        state.status = AgentLifecycleStatus.RUNNING
        state.update_progress(ProgressPhase.PREPARING)
    with bind_agent_context(state):
        try:
            result = _ORCHESTRATOR.run(main_state)
        except AgentStatePersistenceError:
            raise
        except Exception:
            main_state.main_agent_state.finish_execution(failed=True)
            raise
    completed = main_state.main_agent_state
    completed.finish_execution(failed=(
        completed.result.answer_status == AnswerStatus.FAILED
        or completed.result.execution_status == ExecutionStatus.FAILED
    ))
    return result
