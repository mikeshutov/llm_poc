import pytest

from agent_runtime.constants import NodeName
from agent_runtime.models.decision import DecisionStatus
from agent_runtime.persistence.lifecycle import persisted_operation
from agent_runtime.strategies.react.decision import DecisionResult
from agents.main import agent as main_reasoner
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY


@pytest.mark.parametrize("node", [None, NodeName.PLANNER, NodeName.EXECUTOR, NodeName.SYNTHESIZE])
def test_progress_node_uses_canonical_database_values(
    execution_state_factory, agent_state_row_factory, agent_state_repository_factory, node,
):
    state = execution_state_factory(message_cursor=7)
    state.update_progress(node, message="Explicit operation message")
    row = agent_state_row_factory(state)
    row["progress_node"] = node.value if node is not None else None
    repository, cursor = agent_state_repository_factory(row={"revision": 1}, rows=[row])
    repository.save(state)
    assert cursor.execute.call_args.args[1][6] == row["progress_node"]
    assert "progress_node" in cursor.execute.call_args.args[0]
    restored = repository.load(state.execution.id, state_type=type(state),
                               resolve_tool=GLOBAL_TOOL_REGISTRY.get, llm=object())
    assert restored.progress.node is node
    assert restored.progress.message == "Explicit operation message"
    assert restored.execution.message_cursor == 7


def test_operation_records_node_without_inventing_a_message(execution_state_factory, record_agent_saves):
    state = execution_state_factory(revision=1)
    state.progress.message = "Existing user-facing message"
    saved = record_agent_saves()

    @persisted_operation(NodeName.EXECUTOR)
    def run(active):
        assert active.progress.node is NodeName.EXECUTOR
        assert saved[-1]["progress_node"] is NodeName.EXECUTOR
        assert active.progress.message == "Existing user-facing message"
        return active

    run(state)
    assert len(saved) == 2


@pytest.mark.parametrize("node,runner", [
    (NodeName.REASONER, main_reasoner.run_reasoner),
    (NodeName.SYNTHESIZE, main_reasoner.run_synthesize),
])
def test_main_reasoner_operations_report_their_own_node(
    execution_state_factory, record_agent_saves, plan_factory, monkeypatch, node, runner,
):
    state = execution_state_factory(revision=1)
    saved = record_agent_saves()

    def decide(active, **kwargs):
        assert active.progress.node is node
        assert saved[-1]["progress_node"] is node
        assert kwargs["callsite"] == f"{NodeName.MAIN_REQUEST_STRATEGY.value}.{node.value}"
        return DecisionResult(plan=plan_factory(steps=[]), status=DecisionStatus.SATISFIED,
                              raw_content='{"result": [{"content": "Done", "evidence_ids": []}]}')

    monkeypatch.setattr(main_reasoner, "run_decision", decide)
    runner(state)
    assert state.progress.node is node
