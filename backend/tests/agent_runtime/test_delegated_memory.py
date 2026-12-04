import pytest

from agent_runtime.execution.tool_executor import run_executor
from agent_runtime.context import current_agent_state
from agent_runtime.models.decision import DecisionStatus
from agent_runtime.strategies.react.decision import DecisionResult
from agents.delegate.profile import DELEGATE_PROFILE
from agents.research.profile import RESEARCH_PROFILE
from capabilities.discovery.models import AvailableTool, CapabilityDiscoveryResult
from capabilities.registry.global_registry import available_agent_tools, register_agent_tools


@pytest.fixture
def delegated_add_checkpoint(runtime_workspace, delegated_agent_state_factory):
    return delegated_agent_state_factory(task="Research one subquestion", evidence_ids=["ev-1"])


def test_delegation_discovers_then_runs_with_memory_and_signals_completion(
    plan_factory,
    plan_step_factory,
    delegated_add_checkpoint,
    tmp_path,
    monkeypatch,
):
    events = []

    def discover(state, *, include_agents, query, allowed_tool_names):
        events.append("discovery")
        assert current_agent_state.get().agent_profile is DELEGATE_PROFILE
        assert current_agent_state.get().execution_context is state.execution_context
        assert not include_agents
        assert allowed_tool_names == DELEGATE_PROFILE.tool_names
        assert query == "Research one subquestion"
        assert state.inputs.task == query
        return CapabilityDiscoveryResult(tools=[AvailableTool(name="math_calculate", category="math")])

    def decide(state, **kwargs):
        events.append("llm")
        assert current_agent_state.get().agent_profile is DELEGATE_PROFILE
        assert state.inputs.discovered_capabilities.tools[0].name == "math_calculate"
        assert not state.inputs.discovered_attribute_types
        assert state.inputs.evidence_ids == ["ev-1"]
        assert state.checkpoints.entries == []
        assert state.checkpoints.render() == ""
        return DecisionResult(status=DecisionStatus.CONTINUE, plan=plan_factory(steps=[plan_step_factory(
            id="M1", tool="add_checkpoint", plan="Save the completed task",
            args={"note": "Finished. Supporting evidence: ev-1", "task_completed": True},
        )]))

    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", discover)
    monkeypatch.setattr("agent_runtime.strategies.react.graph.run_decision", decide)

    run_executor(delegated_add_checkpoint)

    result = delegated_add_checkpoint.direct_tool_results[0]
    assert events == ["discovery", "llm"], result.model_dump(mode="json")
    assert result.state.status == "completed"
    assert "Finished. Supporting evidence: ev-1" in result.result["checkpoints"]
    assert "checkpoint_path" not in result.result
    assert result.state.reason is None
    assert result.evidence == []
    assert result.plan_step_id == delegated_add_checkpoint.node_states.planner.plan.steps[0].db_id
    assert delegated_add_checkpoint.available_agent_states["delegate"].inputs.task == ""


def test_explicitly_registered_research_retains_its_default_delegate(
    plan_factory,
    plan_step_factory,
    agent_profile_factory,
    agent_state_factory,
    monkeypatch,
):
    parent = agent_state_factory(profile=agent_profile_factory(name="coordinator", scope="main_agent"))
    research = agent_state_factory(profile=RESEARCH_PROFILE)
    register_agent_tools([RESEARCH_PROFILE])
    delegate = agent_state_factory(profile=DELEGATE_PROFILE)
    parent.available_agent_states = {"research": research, "delegate": delegate}
    parent.node_states.planner.plan = plan_factory(steps=[plan_step_factory(
        id="E1", tool="research", plan="Research the topic", args={"task": "Research a topic"},
    )])
    seen = []

    def run_child(state):
        seen.extend(tool.name for tool in available_agent_tools(state))
        return state

    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: run_child)
    run_executor(parent)

    assert "delegate" in seen
    assert "research" not in seen
    assert research.inputs.task == ""
