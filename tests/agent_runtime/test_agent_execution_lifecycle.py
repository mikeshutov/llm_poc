import threading

import pytest

from agent_runtime.context import current_agent_state
from agent_runtime.execution.tool_executor import execute_agent_tool, run_executor
from agent_runtime.models.agent_profile import AgentExecutionStrategy
from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus
from agents.delegate.profile import DELEGATE_PROFILE
from capabilities.adapters.workspace.checkpoint import add_checkpoint
from capabilities.discovery.models import AvailableTool, CapabilityDiscoveryResult
from capabilities.registry.tools import TOOL_CATEGORIES, CHECKPOINT_TOOLS


@pytest.fixture
def memory_delegation(runtime_workspace, delegated_agent_state_factory, agent_profile_factory):
    profile = agent_profile_factory(
        name="delegate", execution_strategy=AgentExecutionStrategy.REACT,
        excluded_categories=set(TOOL_CATEGORIES), static_tools=list(CHECKPOINT_TOOLS),
    )
    return delegated_agent_state_factory(
        child_profile=profile, task="Research one subquestion", evidence_ids=["ev-1"],
    )


@pytest.mark.parametrize("reuse_evidence", [False, True])
def test_delegation_initializes_memory_before_discovery_and_returns_saved_state(
    memory_delegation, runtime_workspace, monkeypatch, reuse_evidence,
):
    events = []
    child = memory_delegation.available_agent_states["delegate"]

    def discover(state, *, include_agents, query, allowed_tool_names):
        events.append("discovery")
        assert current_agent_state.get() is state
        assert not include_agents
        assert allowed_tool_names == child.agent_profile.tool_names
        assert query == state.inputs.task == "Research one subquestion"
        assert state.checkpoints.entries == []
        assert state.checkpoints.render() == ""
        return CapabilityDiscoveryResult(tools=[AvailableTool(name="math_calculate", category="math")])

    def run_child(state):
        events.append("strategy")
        assert current_agent_state.get() is state
        assert state.inputs.evidence_ids == ["ev-1"]
        assert not state.inputs.discovered_attribute_types
        assert state.inputs.discovered_capabilities.tools[0].name == "math_calculate"
        saved = add_checkpoint.invoke({"note": "Finished. Supporting evidence: ev-1"})
        if reuse_evidence:
            state.direct_tool_results.append(saved)
            assert saved.evidence == []
        state.result = state.result.copy(
            answer_status=AnswerStatus.SUCCESS, execution_status=ExecutionStatus.SUCCESS,
        )
        return state

    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", discover)
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: run_child)
    run_executor(memory_delegation)

    result = memory_delegation.direct_tool_results[0]
    assert events == ["discovery", "strategy"]
    assert result.state.status == "completed"
    assert "Finished. Supporting evidence: ev-1" in result.result["checkpoints"]
    assert "checkpoint_path" not in result.result
    assert result.state.reason is None
    assert result.evidence == []
    assert result.plan_step_id == memory_delegation.node_states.planner.plan.steps[0].db_id
    assert child.inputs.task == ""
    assert child.checkpoints.entries == []
    assert current_agent_state.get() is None


@pytest.mark.parametrize("failure_stage", ["discovery", "strategy"])
def test_failed_delegation_preserves_memory_handoff(memory_delegation, monkeypatch, failure_stage):
    def fail(state):
        assert state.checkpoints.entries == []
        raise RuntimeError("Provider unavailable")

    def discover(state, **kwargs):
        if failure_stage == "discovery":
            return fail(state)
        return CapabilityDiscoveryResult()

    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", discover)
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: fail)
    run_executor(memory_delegation)

    result = memory_delegation.direct_tool_results[0]
    assert result.state.status == "failed"
    assert result.state.reason == "Provider unavailable"
    assert result.result["checkpoints"] == ""
    assert result.evidence == []
    assert current_agent_state.get() is None


def test_delegation_without_memory_preserves_exception_behavior(
    delegated_agent_state_factory, agent_profile_factory, monkeypatch,
):
    parent = delegated_agent_state_factory(child_profile=agent_profile_factory(name="delegate"))

    def fail(state):
        raise RuntimeError("Provider unavailable")

    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: fail)
    result = execute_agent_tool(parent, "delegate", {"task": "Do the work"})
    assert result.state.status == "failed"
    assert result.state.reason == "Provider unavailable"
    assert result.result["checkpoints"] == ""
    assert current_agent_state.get() is None


def test_parallel_calls_to_same_agent_have_isolated_state_and_memory(
    runtime_workspace, delegated_agent_state_factory, plan_factory, plan_step_factory, monkeypatch,
):
    parent = delegated_agent_state_factory(child_profile=DELEGATE_PROFILE)
    template = parent.available_agent_states["delegate"]
    tasks = ["Research first question", "Research second question"]
    parent.begin_plan(plan_factory(steps=[
        plan_step_factory(id=f"E{index}", tool="delegate", args={"task": task})
        for index, task in enumerate(tasks)
    ]))
    running = threading.Barrier(2)
    children = []

    def run_child(state):
        assert current_agent_state.get() is state
        assert state is not template
        children.append(state)
        add_checkpoint.invoke({"note": state.inputs.task})
        running.wait(timeout=5)
        assert current_agent_state.get() is state
        assert state.inputs.task in state.checkpoints.render()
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

    results = parent.direct_tool_results
    assert all(task in result.result["checkpoints"] for result, task in zip(results, tasks))
    assert children[0].checkpoints is not children[1].checkpoints
    assert all(result.state.status == "completed" for result in results)
    assert len(children) == 2
    assert children[0].node_states is not children[1].node_states
    assert children[0].reasoner_message_history is not children[1].reasoner_message_history
    assert template.inputs.task == ""
    assert template.checkpoints.entries == []
    assert current_agent_state.get() is None
