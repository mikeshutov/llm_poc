import threading

import pytest

from agent_runtime.context import current_agent_state
from agent_runtime.execution.tool_executor import run_executor
from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus
from capabilities.discovery.models import AvailableTool, CapabilityDiscoveryResult
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, UnknownToolError
from capabilities.adapters.workspace.checkpoint import add_checkpoint
from retrieval.evidence import ToolResult
from tests.fixtures.evidence import selected_evidence


@pytest.mark.parametrize("include_evidence", [False, True])
def test_delegation_discovers_before_execution_and_returns_selected_findings_without_files(
    delegated_agent_state_factory, evidence_factory, runtime_workspace, monkeypatch, include_evidence,
):
    evidence = evidence_factory(summary="Verified source")
    parent = delegated_agent_state_factory(task="Research one subquestion", evidence_ids=[evidence.id])
    template = parent.available_agent_states["delegate"]
    events = []

    def discover(state, *, include_agents, query, allowed_tool_names):
        events.append("discovery")
        assert current_agent_state.get() is state
        assert not include_agents
        assert allowed_tool_names == template.agent_profile.tool_names
        assert query == state.inputs.task == "Research one subquestion"
        return CapabilityDiscoveryResult(tools=[AvailableTool(name="math_calculate", category="math")])

    def run_child(state):
        events.append("strategy")
        assert current_agent_state.get() is state
        assert state.inputs.evidence_ids == [evidence.id]
        assert not state.inputs.discovered_attribute_types
        assert state.inputs.discovered_capabilities.tools[0].name == "math_calculate"
        if include_evidence:
            state.direct_tool_results.append(ToolResult(evidence=[evidence]))
        add_checkpoint.invoke({
            "note": "Verified delegated findings.",
            "relevant_evidence": selected_evidence(evidence.id) if include_evidence else [],
        })
        state.result = state.result.copy(answer_status=AnswerStatus.SUCCESS, execution_status=ExecutionStatus.SUCCESS)
        return state

    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", discover)
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: run_child)
    run_executor(parent)

    result = parent.direct_tool_results[0]
    assert events == ["discovery", "strategy"]
    assert result.state.status == "completed"
    assert result.result["relevant_evidence"] == (selected_evidence(evidence.id) if include_evidence else [])
    assert "Verified delegated findings." in result.result["checkpoints"]
    assert result.evidence == []
    assert result.plan_step_id == parent.node_states.planner.plan.steps[0].db_id
    assert template.inputs.task == ""
    assert current_agent_state.get() is None
    assert list(runtime_workspace.iterdir()) == []


def test_file_backed_memory_is_not_exposed_by_runtime_profiles(agent_state_factory):
    state = agent_state_factory()
    assert "working_memory_template" not in state.agent_profile.__dataclass_fields__
    assert "working_memory_file_name" not in state.__dataclass_fields__
    assert not hasattr(state, "read_working_memory")
    with pytest.raises(UnknownToolError):
        GLOBAL_TOOL_REGISTRY.get("update_memory_state")


def test_parallel_delegations_isolate_mutable_run_state(
    delegated_agent_state_factory, evidence_factory, plan_factory, plan_step_factory, monkeypatch,
):
    parent = delegated_agent_state_factory()
    template = parent.available_agent_states["delegate"]
    sources = [evidence_factory(summary=f"Finding {index}") for index in range(2)]
    tasks = [f"Investigate question {index}" for index in range(2)]
    parent.begin_plan(plan_factory(steps=[
        plan_step_factory(id=f"E{index}", tool="delegate", args={
            "task": task, "evidence_ids": [source.id],
        })
        for index, (task, source) in enumerate(zip(tasks, sources))
    ]))
    running = threading.Barrier(2)
    children = {}

    def run_child(state):
        assert current_agent_state.get() is state
        children[state.inputs.task] = state
        source = sources[tasks.index(state.inputs.task)]
        state.direct_tool_results.append(ToolResult(evidence=[source]))
        add_checkpoint.invoke({"relevant_evidence": selected_evidence(source.id)})
        state.evidence_refs["ev_1"] = source.id
        running.wait(timeout=5)
        assert current_agent_state.get() is state
        assert state.inputs.evidence_ids == [source.id]
        assert state.evidence_refs == {"ev_1": source.id}
        state.result = state.result.copy(
            answer_status=AnswerStatus.SUCCESS, execution_status=ExecutionStatus.SUCCESS,
        )
        return state

    monkeypatch.setattr(
        "agent_runtime.execution.tool_executor.capability_discovery",
        lambda state, **kwargs: CapabilityDiscoveryResult(),
    )
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: run_child)

    run_executor(parent)

    first, second = (children[task] for task in tasks)
    assert first is not second and first is not template and second is not template
    for attribute in ("inputs", "node_states", "reasoner_message_history", "direct_tool_results", "evidence_refs", "checkpoints"):
        assert getattr(first, attribute) is not getattr(second, attribute)
    assert template.inputs.task == ""
    assert template.direct_tool_results == []
    assert template.evidence_refs == {}
    assert all(result.state.status == "completed" for result in parent.direct_tool_results)
    assert all(result.evidence == [] for result in parent.direct_tool_results)
    assert [result.result["relevant_evidence"] for result in parent.direct_tool_results] == [
        selected_evidence(source.id) for source in sources
    ]
    assert current_agent_state.get() is None
