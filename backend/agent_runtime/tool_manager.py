"""Resolve the tools an agent may expose and execute for the current state."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent_runtime.models.agent_state import AgentState


class ToolManager:
    """Single source of truth for profile, capability, and static tool eligibility."""

    def get_static_tools(self, state: "AgentState") -> list[object]:
        """Return profile tools that do not depend on capability discovery."""
        return list(state.agent_profile.static_tools)

    def get_profile_tools(
        self,
        state: "AgentState",
    ) -> list[object]:
        """Return every tool allowed by the profile before request discovery filters."""
        allowed_categories = state.agent_profile.tool_categories
        tools_by_name = {
            tool.name: tool
            for category in allowed_categories.values()
            for tool in category.tools
        }
        tools_by_name.update({tool.name: tool for tool in self.get_static_tools(state)})
        return list(tools_by_name.values())

    def get_profile_tool_names(
        self,
        state: "AgentState",
    ) -> set[str]:
        """Return profile tool names before request discovery filters."""
        return {tool.name for tool in self.get_profile_tools(state)}

    def get_eligible_agent_tools(self, state: "AgentState") -> list[object]:
        """Return delegation tools allowed for this state after discovery filters."""
        from capabilities.registry.global_registry import (
            AgentTool,
            GLOBAL_TOOL_REGISTRY,
            register_default_tools,
        )

        if not state.agent_profile.can_delegate_agents:
            return []
        register_default_tools()
        capabilities = state.inputs.discovered_capabilities
        discovered = None if capabilities is None else {agent.agent for agent in capabilities.agents}
        defaults = state.agent_profile.default_available_agent_names
        tools: list[object] = []
        for tool in GLOBAL_TOOL_REGISTRY.list_tools(
            user_id=state.execution_context.user_profile.user_id,
        ):
            if not isinstance(tool, AgentTool):
                continue
            name = tool.name
            if name == state.agent_profile.name or not tool.agent_profile.delegatable:
                continue
            if discovered is not None and name not in discovered and name not in defaults:
                continue
            tools.append(tool)
        return tools

    def get_eligible_tools(
        self,
        state: "AgentState",
        allowed_categories: dict[str, Any],
    ) -> list[object]:
        """Return tools eligible for this state after profile and discovery filters."""
        requested_categories = set(state.inputs.tool_category_names)
        requested_tools = set(state.inputs.tool_names)

        if requested_categories:
            tools_by_name = {
                tool.name: tool
                for category_name, category in allowed_categories.items()
                if category_name in requested_categories
                for tool in category.tools
            }
            tools_by_name.update({tool.name: tool for tool in self.get_static_tools(state)})
        else:
            tools_by_name = {
                tool.name: tool
                for tool in self.get_profile_tools(state)
            }

        if requested_tools:
            tools_by_name = {
                name: tool for name, tool in tools_by_name.items() if name in requested_tools
            }

        if state.inputs.discovered_capabilities is not None:
            discovered_names = {
                tool.name for tool in state.inputs.discovered_capabilities.tools
            }
            discovered_names.update(tool.name for tool in self.get_static_tools(state))
            tools_by_name = {
                name: tool for name, tool in tools_by_name.items() if name in discovered_names
            }

        return list(tools_by_name.values())
