import pytest
from uuid import uuid4

from agent_runtime.context import bind_agent_context, current_agent_state
from agent_runtime.execution.tool_executor import execute_agent_tool, run_executor
from agent_runtime.models.agent_profile import AgentExecutionStrategy
from capabilities.discovery.models import CapabilityDiscoveryResult
from retrieval.evidence import ToolOutcomeStatus


@pytest.mark.parametrize("with_memory", [False, True])
@pytest.mark.parametrize("phase", ["initialize", "discover", "run"])
def test_agent_errors_are_normalized_without_depending_on_memory_files(
    phase, with_memory, monkeypatch, runtime_workspace,
    delegated_agent_state_factory, agent_profile_factory,
):
    profile = agent_profile_factory(
        name="delegate", execution_strategy=AgentExecutionStrategy.REACT,
        working_memory_template="# Working memory\n{{ objective }}" if with_memory else "",
    )
    parent = delegated_agent_state_factory(child_profile=profile)
    template = parent.available_agent_states["delegate"]

    def fail(*args, **kwargs):
        active = current_agent_state.get()
        assert active is not None and active is not parent
        raise RuntimeError(f"{phase} failed")

    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", lambda *args, **kwargs: CapabilityDiscoveryResult())
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: lambda child: child)
    if phase == "initialize":
        monkeypatch.setattr("agent_runtime.execution.tool_executor.initialize_working_memory_file", fail)
    elif phase == "discover":
        monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", fail)
    else:
        monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: fail)

    with bind_agent_context(parent):
        result = execute_agent_tool(parent, "delegate", {"task": "Delegated task"})
        assert current_agent_state.get() is parent

    assert result.tool_name == "delegate"
    assert result.status == "error"
    assert result.state.status == ToolOutcomeStatus.FAILED
    assert result.state.reason == f"{phase} failed"
    assert template.result.answer_status.value == "pending"


def test_executor_persists_failed_delegation_as_a_failed_agent_outcome(
    monkeypatch, delegated_agent_state_factory, recording_tool_repository,
):
    parent = delegated_agent_state_factory()
    parent.execution_context.roundtrip_id = uuid4()

    def fail(child):
        raise RuntimeError("Agent runner failed")

    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", lambda *args, **kwargs: CapabilityDiscoveryResult())
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: fail)
    run_executor(parent)
    record = next(iter(recording_tool_repository.records.values()))
    assert record["status"] == "error"
    assert record["output_payload"].tool_name == "delegate"
    assert record["output_payload"].state.status == ToolOutcomeStatus.FAILED
    assert record["output_payload"].state.reason == "Agent runner failed"
