from types import SimpleNamespace

import pytest

from agents.discovery.load_agents import load_agents
from agents.models.agent import AgentType
from agents.research.profile import RESEARCH_PROFILE
from capabilities.discovery.capability_discovery import _discover_agent_profiles
from capabilities.registry.global_registry import (
    register_agent_tools, GLOBAL_TOOL_REGISTRY, REGISTERED_AGENTS, UnknownToolError,
)


def test_builtin_research_is_not_registered_but_implementation_remains():
    assert RESEARCH_PROFILE.name == "research"
    assert "research" not in {profile.name for profile in REGISTERED_AGENTS}
    with pytest.raises(UnknownToolError):
        GLOBAL_TOOL_REGISTRY.get("research")


def test_saved_system_research_cannot_reappear_in_discovery(monkeypatch, db_agent_factory, agent_state_factory):
    saved = db_agent_factory(agent_type=AgentType.SYSTEM, name="research")
    monkeypatch.setattr("capabilities.discovery.capability_discovery.get_agent_repo", lambda: SimpleNamespace(
        list_system_agents=lambda: [saved], list_relevant_for_user=lambda *args, **kwargs: [],
    ))
    state = agent_state_factory()
    register_agent_tools([RESEARCH_PROFILE])
    profiles = _discover_agent_profiles(state, [1.0])
    assert "research" not in {profile.name for profile in profiles}


def test_user_owned_research_agent_is_not_disabled(monkeypatch, db_agent_factory, agent_state_factory):
    saved = db_agent_factory(user_id="alice", name="research")
    monkeypatch.setattr("capabilities.discovery.capability_discovery.get_agent_repo", lambda: SimpleNamespace(
        list_system_agents=lambda: [], list_relevant_for_user=lambda *args, **kwargs: [saved],
    ))
    profiles = _discover_agent_profiles(agent_state_factory(user_id="alice"), [1.0])
    assert "research" in {profile.name for profile in profiles}


@pytest.mark.parametrize("agent_type, expected", [(AgentType.SYSTEM, False), (AgentType.USER, True)])
def test_request_loading_filters_only_system_research(
    agent_type, expected, monkeypatch, db_agent_factory, main_state_factory, execution_context_factory,
):
    saved = db_agent_factory(agent_type=agent_type, user_id="alice" if agent_type == AgentType.USER else None, name="research")
    monkeypatch.setattr("agents.discovery.load_agents.get_agent_repo", lambda: SimpleNamespace(
        list_for_user=lambda *args: [saved], list_relevant_for_user=lambda *args, **kwargs: [saved],
    ))
    monkeypatch.setattr("agents.discovery.load_agents.embed_text", lambda *args: [1.0])
    state = main_state_factory(task="Research the topic", execution_context=execution_context_factory(user_id="alice"))
    load_agents(state)
    assert ("research" in {profile.name for profile in state.agent_profiles}) is expected
