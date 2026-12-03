from agents.coding.profile import CODING_PROFILE, build_coding_profile
from capabilities.registry.global_registry import REGISTERED_AGENTS, available_agent_tools
from agent_runtime.models.agent_profile import AgentExecutionStrategy, AgentName
from agents.delegate.profile import DELEGATE_PROFILE
from capabilities.discovery.models import CapabilityDiscoveryResult


def test_coding_agent_is_general_purpose_and_seeded() -> None:
    assert CODING_PROFILE.name == AgentName.CODING
    assert CODING_PROFILE.description.startswith(
        "An agent capable of generating, executing, and validating code to solve computational tasks."
    )
    assert CODING_PROFILE.execution_strategy == AgentExecutionStrategy.PLANNER_EXECUTOR_EVALUATOR
    assert CODING_PROFILE.uses_checkpoints
    assert CODING_PROFILE in REGISTERED_AGENTS


def test_coding_agent_can_delegate_small_tasks_even_without_discovered_agents(agent_state_factory) -> None:
    state = agent_state_factory(profile=CODING_PROFILE)
    state.inputs.discovered_capabilities = CapabilityDiscoveryResult()
    state.available_agent_states = {
        AgentName.DELEGATE: agent_state_factory(profile=DELEGATE_PROFILE),
    }

    assert CODING_PROFILE.can_delegate_agents
    assert CODING_PROFILE.default_available_agent_names == {AgentName.DELEGATE}
    assert {tool.name for tool in available_agent_tools(state)} == {AgentName.DELEGATE}
    assert "Delegate focused small edits or reasoning tasks" in CODING_PROFILE.planner_instruction
    assert "avoid overlapping edits to the same file" in CODING_PROFILE.planner_instruction


def test_coding_agent_can_delegate_small_tasks_even_without_discovered_agents(agent_state_factory) -> None:
    state = agent_state_factory(profile=CODING_PROFILE)
    state.inputs.discovered_capabilities = CapabilityDiscoveryResult()
    state.available_agent_states = {
        AgentName.DELEGATE: agent_state_factory(profile=DELEGATE_PROFILE),
    }
    assert {tool.name for tool in available_agent_tools(state)} == {AgentName.DELEGATE}
    assert "Delegate focused small edits or reasoning tasks" in CODING_PROFILE.planner_instruction
    assert "avoid overlapping edits to the same file" in CODING_PROFILE.planner_instruction


def test_coding_profile_can_be_rebuilt() -> None:
    profile = build_coding_profile()

    assert {tool.name for tool in profile.tools} == {
        "add_checkpoint",
        "math_calculate",
        "code_execute",
        "finance_exchange_rates",
        "finance_stock_price",
        "finance_crypto_markets",
        "finance_crypto_historical_prices",
        "memory_lookup_evidence",
        "web_fetch",
        "workspace_file_write",
        "workspace_file_read",
        "workspace_file_edit",
        "workspace_file_list",
        "workspace_file_delete",
        "workspace_file_promote",
        "add_checkpoint",
    }
