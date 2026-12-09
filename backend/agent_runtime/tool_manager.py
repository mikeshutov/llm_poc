from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_runtime.models.agent_state import AgentState


class ToolManager:
    def get_static_tools(self, state: "AgentState") -> list[object]:
        return list(state.agent_profile.static_tools)

    def get_profile_tools(
        self,
        state: "AgentState",
    ) -> list[object]:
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
        return {tool.name for tool in self.get_profile_tools(state)}

    def get_eligible_agent_tools(self, state: "AgentState") -> list[object]:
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

    def get_agent_tools_for_state(self, state: "AgentState") -> dict[str, object]:
        from capabilities.registry.global_registry import (
            AgentTool,
            GLOBAL_TOOL_REGISTRY,
        )

        tools_by_name = {tool.name: tool for tool in self.get_eligible_agent_tools(state)}
        for tool in state.agent_profile.tools_by_name.values():
            target = (getattr(tool, "metadata", None) or {}).get("agent_name")
            if not target:
                continue
            registered = GLOBAL_TOOL_REGISTRY.get(
                target,
                user_id=state.execution_context.user_profile.user_id,
            )
            if not isinstance(registered, AgentTool):
                raise ValueError(f"Registered executable {target!r} is not an agent tool")
            tools_by_name[target] = registered
        return tools_by_name

    def get_eligible_tool_names(self, state: "AgentState") -> set[str]:
        return {
            tool.name
            for tool in (
                *self.get_eligible_tools(state),
                *self.get_eligible_agent_tools(state),
            )
        }

    def get_eligible_tools(
        self,
        state: "AgentState",
    ) -> list[object]:
        allowed_categories = state.agent_profile.tool_categories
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

    def get_eligible_tools_with_rules(
        self,
        state: "AgentState",
    ) -> tuple[list[object], dict[str, list[str]]]:
        eligible_tools = self.get_eligible_tools(state)
        eligible_tool_names = {tool.name for tool in eligible_tools}
        requested_categories = set(state.inputs.tool_category_names)
        categories = state.agent_profile.tool_categories
        rules = {
            name: list(category.rules)
            for name, category in categories.items()
            if category.rules
            and (not requested_categories or name in requested_categories)
            and any(tool.name in eligible_tool_names for tool in category.tools)
        }
        for tool in eligible_tools:
            tool_rules = tuple(getattr(tool, "rules", ()) or ())
            if tool_rules:
                rules[tool.name] = list(tool_rules)
        return eligible_tools, rules
