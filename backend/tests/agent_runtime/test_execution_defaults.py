from capabilities.discovery.models import AvailableAgent, CapabilityDiscoveryResult
from inspect import signature
from uuid import uuid4

import pytest

from agent_runtime.execution.tool_executor import run_executor
from agent_runtime.models.agent_profile import DEFAULT_MAX_TURNS
from agents.repository.user_agent_repository import AgentRepository
from capabilities.registry import global_registry
from retrieval.evidence import ToolResult


def test_agent_defaults_and_explicit_overrides(agent_profile_factory, db_agent_factory):
    profile = agent_profile_factory()
    assert profile.max_turns == DEFAULT_MAX_TURNS == 20
    assert profile.can_run_concurrently
    custom = agent_profile_factory(max_turns=3, can_run_concurrently=False)
    assert custom.max_turns == 3
    assert not custom.can_run_concurrently
    assert db_agent_factory(user_id="alice").max_turns == DEFAULT_MAX_TURNS
    assert signature(AgentRepository.upsert).parameters["max_turns"].default == DEFAULT_MAX_TURNS


def test_registered_agents_use_safe_concurrency_defaults():
    for profile in global_registry.REGISTERED_AGENTS:
        assert profile.max_turns == DEFAULT_MAX_TURNS
        assert profile.can_run_concurrently == (profile.name != "profile_management")


@pytest.mark.parametrize("persisted", [False, True])
def test_duplicate_limit_is_per_run_across_batches(
    monkeypatch, agent_state_factory, execution_context_factory,
    plan_factory, plan_step_factory, recording_tool_repository, persisted,
):
    context = execution_context_factory(roundtrip_id=uuid4() if persisted else None)
    calls = []

    def execute(**kwargs):
        calls.append(kwargs)
        return ToolResult(result={"ok": True})

    monkeypatch.setattr("agent_runtime.execution.tool_executor.call_tool", execute)
    first = agent_state_factory(execution_context=context, plan=plan_factory(steps=[
        plan_step_factory(tool="test_tool", args={}),
    ]))
    sibling = agent_state_factory(execution_context=context, plan=plan_factory(steps=[
        plan_step_factory(tool="test_tool", args={}),
    ]))
    for state in (first, sibling):
        for _ in range(3):
            run_executor(state)
        assert len(state.executed_request_signatures) == 2
        assert state.gather_tool_results()[-1].result["status"] == "duplicate"
    assert len(calls) == 4


def test_unregistered_agent_does_not_hide_other_available_agents(
    agent_state_factory, agent_profile_factory,
):
    parent = agent_state_factory()
    parent.inputs.discovered_capabilities = CapabilityDiscoveryResult(agents=[
        AvailableAgent(agent="missing"), AvailableAgent(agent="document_writing"),
    ])
    from agent_runtime.tool_manager import ToolManager

    available = {tool.name for tool in ToolManager().get_eligible_agent_tools(parent)}
    assert "document_writing" in available
    assert "missing" not in available
