from agent_runtime.strategies.react.subagent_prompt import build_subagent_decision_prompt
from agent_runtime.execution.tool_executor import run_executor
from agents.delegate.profile import DELEGATE_PROFILE
from capabilities.discovery.models import AvailableTool, CapabilityDiscoveryResult
from capabilities.registry.tools import TOOL_CATEGORIES


def test_delegate_domain_permissions_come_from_its_profile():
    assert DELEGATE_PROFILE.allowed_categories
    assert not DELEGATE_PROFILE.excluded_categories
    assert DELEGATE_PROFILE.allowed_categories <= TOOL_CATEGORIES.keys()
    assert {
        "web_search", "web_fetch", "search_facts", "math_calculate", "discover_capabilities",
        "memory_lookup_evidence", "workspace_file_write", "workspace_file_edit",
        "workspace_file_read", "workspace_file_promote",
    } <= DELEGATE_PROFILE.tool_names
    assert "file_delete" not in DELEGATE_PROFILE.tool_names
    assert "writing_templates" not in DELEGATE_PROFILE.tool_names
    assert not DELEGATE_PROFILE.can_delegate_agents


def test_delegate_prompt_keeps_scope_without_prescribing_a_handoff(agent_state_factory):
    state = agent_state_factory(profile=DELEGATE_PROFILE, task="Check the sources")

    prompt, _ = build_subagent_decision_prompt(state)

    assert DELEGATE_PROFILE.planner_instruction in prompt.instruction
    assert "Stay within its scope" in prompt.instruction
    assert "supporting evidence" in prompt.instruction
    assert "Return the completed result" not in prompt.instruction
    assert "parent's final report" not in prompt.instruction


def test_delegates_discover_research_and_lookup_before_first_reasoning_prompt(
    monkeypatch, delegated_agent_state_factory,
):
    parent = delegated_agent_state_factory(task="Research sources and create a brief")
    required = {"web_search", "web_fetch", "memory_lookup_evidence"}
    discovered = []

    def discover(state, *, include_agents, query, allowed_tool_names):
        assert state.agent_profile.name == "delegate"
        assert not include_agents
        assert query == "Research sources and create a brief"
        assert required <= allowed_tool_names
        discovered.append(state)
        return CapabilityDiscoveryResult(tools=[AvailableTool(name=name, description=name) for name in sorted(required)])

    def reason(child):
        assert discovered == [child]
        _, tools = build_subagent_decision_prompt(child)
        assert required | {
            "discover_capabilities", "workspace_file_write", "workspace_file_edit", "workspace_file_promote",
        } <= {tool.name for tool in tools}
        return child

    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", discover)
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: reason)
    run_executor(parent)
    assert len(discovered) == 1
    assert not parent.gather_tool_results()[-1].result.get("error")
