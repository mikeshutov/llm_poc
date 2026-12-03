from __future__ import annotations

from types import SimpleNamespace


from llm.conversation_model_config import MAIN_AGENT_MODEL_SCOPE
from agent_runtime.models.agent_profile import AgentExecutionStrategy, AgentProfile
from capabilities.registry.constants import (
    TOOL_CATEGORY_PRODUCTS,
)
from capabilities.registry.tools import CHECKPOINT_TOOLS
from capabilities.registry.tools import TOOL_CATEGORIES
from capabilities.registry.global_registry import REGISTERED_AGENTS
from agents.main.request import TOP_LEVEL_PROFILE


def test_default_turn_limit_is_twenty_for_builtin_agents() -> None:
    for profile in [TOP_LEVEL_PROFILE, *REGISTERED_AGENTS]:
        assert profile.max_turns == 20, profile.name


def test_profile_turn_limit_can_be_overridden() -> None:
    profile = AgentProfile(name="short_run", scope=MAIN_AGENT_MODEL_SCOPE, max_turns=3)

    assert profile.max_turns == 3


def test_agent_profile_caches_resolved_tools_from_constructor_inputs() -> None:
    profile = AgentProfile(
        name="test_agent",
        scope=MAIN_AGENT_MODEL_SCOPE,
        allowed_categories={TOOL_CATEGORY_PRODUCTS},
        static_tools=[
            SimpleNamespace(name="custom_tool"),
        ],
    )

    expected_category_tool_names = {
        tool.name
        for tool in TOOL_CATEGORIES[TOOL_CATEGORY_PRODUCTS].tools
    }

    assert expected_category_tool_names.issubset(profile.tool_names)
    assert "custom_tool" in profile.tool_names
    assert {tool.name for tool in profile.tools} == profile.tool_names


def test_agent_profile_static_tools_override_category_tools_by_name() -> None:
    category_tool = TOOL_CATEGORIES[TOOL_CATEGORY_PRODUCTS].tools[0]
    replacement_tool = SimpleNamespace(name=category_tool.name, replacement=True)

    profile = AgentProfile(
        name="test_agent",
        scope=MAIN_AGENT_MODEL_SCOPE,
        allowed_categories={TOOL_CATEGORY_PRODUCTS},
        static_tools=[replacement_tool],
    )

    resolved_tool = next(tool for tool in profile.tools if tool.name == category_tool.name)
    assert resolved_tool is replacement_tool


def test_each_strategy_receives_its_default_checkpoint_and_updater() -> None:
    for strategy in AgentExecutionStrategy:
        profile = AgentProfile(
            name=f"{strategy.value}_agent",
            scope=MAIN_AGENT_MODEL_SCOPE,
            execution_strategy=strategy,
            static_tools=list(CHECKPOINT_TOOLS),
        )
        assert "add_checkpoint" in profile.tool_names
        assert profile.uses_checkpoints == (strategy != AgentExecutionStrategy.DIRECT_RETURN)
