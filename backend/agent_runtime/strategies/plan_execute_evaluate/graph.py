from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from langgraph.graph import END, StateGraph

from agent_runtime.strategies.plan_execute_evaluate.validator import validator
from agent_runtime.strategies.plan_execute_evaluate.result_validator import execution_result_router, run_execution_result_validator
from agent_runtime.constants import NodeName
from agent_runtime.models.agent_state import AgentState
from agent_runtime.evaluation import evaluator_router, run_evaluator
from agent_runtime.execution.tool_executor import run_executor
from agent_runtime.planning.planner import run_planner

AgentRouter = Callable[[AgentState], str]


@dataclass(frozen=True)
class PlannerExecutorEvaluatorStrategy:
    execute_router: AgentRouter

    def _compile_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node(NodeName.PLANNER.value, run_planner)
        builder.add_node(NodeName.EVALUATOR.value, run_evaluator)
        builder.add_node(NodeName.EXECUTOR.value, run_executor)
        builder.add_node(NodeName.VALIDATE_EXECUTION_RESULT.value, run_execution_result_validator)
        builder.set_entry_point(NodeName.PLANNER.value)
        builder.add_conditional_edges(NodeName.PLANNER.value, validator, {
            NodeName.EXECUTOR.value: NodeName.EXECUTOR.value,
            NodeName.EVALUATOR.value: NodeName.EVALUATOR.value,
            NodeName.SYNTHESIZE.value: END,
        })
        builder.add_conditional_edges(NodeName.EVALUATOR.value, evaluator_router, {
            NodeName.PLANNER.value: NodeName.PLANNER.value,
            NodeName.SYNTHESIZE.value: END,
        })
        builder.add_edge(NodeName.EXECUTOR.value, NodeName.VALIDATE_EXECUTION_RESULT.value)
        builder.add_conditional_edges(NodeName.VALIDATE_EXECUTION_RESULT.value, execution_result_router, {
            NodeName.PLANNER.value: NodeName.PLANNER.value,
            NodeName.EVALUATOR.value: NodeName.EVALUATOR.value,
            NodeName.SYNTHESIZE.value: END,
            END: END,
        })
        return builder.compile()

    def run(self, agent_state: AgentState, *, thread_id: str) -> AgentState:
        graph = self._compile_graph()
        final_state = graph.invoke(agent_state, config={"configurable": {"thread_id": thread_id}})
        return final_state if isinstance(final_state, AgentState) else AgentState(**final_state)
