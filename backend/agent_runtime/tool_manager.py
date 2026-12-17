from __future__ import annotations

from itertools import chain
from typing import TYPE_CHECKING

from capabilities.registry.models import Tool
from capabilities.registry.tools import STATE_UPDATE_TOOLS
from agent_runtime.models.agent_profile import AgentExecutionStrategy, AgentName

if TYPE_CHECKING:
    from agent_runtime.models.agent_state import AgentState


class ToolManager:
    @staticmethod
    def get_state_update_tools(state: "AgentState", *, for_prompt: bool) -> list[object]:
        if state.agent_profile.execution_strategy == AgentExecutionStrategy.DIRECT_RETURN:
            return []
        if state.completed_tool_call_count - state.state_update_tool_call_cursor <= 1:
            return []
        return list(STATE_UPDATE_TOOLS)

    def get_static_tools(
        self,
        state: "AgentState",
        *,
        for_prompt: bool = False,
    ) -> list[object]:
        tools = list(state.agent_profile.static_tools)
        tools.extend(self.get_state_update_tools(state, for_prompt=for_prompt))
        return tools

    def get_available_tools(
        self,
        state: "AgentState",
        *,
        for_prompt: bool = False,
    ) -> list[object]:
        category_tools = [
            tool
            for category in state.agent_profile.tool_categories.values()
            for tool in category.tools
        ]
        return self._merge_tools(
            category_tools,
            self.get_static_tools(state, for_prompt=for_prompt),
        )

    @staticmethod
    def _merge_tools(*tool_groups: list[object]) -> list[object]:
        return list({tool.name: tool for tool in chain(*tool_groups)}.values())

    @staticmethod
    def get_tool_names(tools: list[Tool]) -> list[str]:
        return [tool.name for tool in tools]

    def get_eligible_agent_tools(self, state: "AgentState") -> list[object]:
        from capabilities.registry.global_registry import (
            AgentTool,
            GLOBAL_TOOL_REGISTRY,
            register_default_tools,
        )

        if (
            not state.agent_profile.can_delegate_agents
            or state.delegation_depth >= state.agent_profile.max_delegation_depth
        ):
            return []
        register_default_tools()
        capabilities = state.inputs.discovered_capabilities
        discovered = None if capabilities is None else {agent.agent for agent in capabilities.agents}
        tools: list[object] = []
        for tool in GLOBAL_TOOL_REGISTRY.list_tools(
            user_id=state.execution_context.user_profile.user_id,
        ):
            if not isinstance(tool, AgentTool):
                continue
            name = tool.name
            if name == state.agent_profile.name or not tool.agent_profile.delegatable:
                continue
            if (
                discovered is not None
                and name not in discovered
                and name not in state.agent_profile.default_available_agent_names
            ):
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
        return set(self.get_tool_names([
            *self.get_eligible_tools(state),
            *self.get_eligible_agent_tools(state),
        ]))

    def get_eligible_tools(
        self,
        state: "AgentState",
        *,
        for_prompt: bool = False,
    ) -> list[object]:
        allowed_categories = state.agent_profile.tool_categories
        requested_categories = set(state.inputs.tool_category_names)
        requested_tools = set(state.inputs.tool_names)
        static_tools = self.get_static_tools(state, for_prompt=for_prompt)

        if requested_categories:
            category_tools = [
                tool
                for category_name, category in allowed_categories.items()
                if category_name in requested_categories
                for tool in category.tools
            ]
        else:
            category_tools = [
                tool
                for category in allowed_categories.values()
                for tool in category.tools
            ]
        tools_by_name = {
            tool.name: tool
            for tool in self._merge_tools(category_tools, static_tools)
        }

        if requested_tools:
            tools_by_name = {
                name: tool for name, tool in tools_by_name.items() if name in requested_tools
            }

        if state.inputs.discovered_capabilities is not None:
            discovered_names = set(self.get_tool_names(state.inputs.discovered_capabilities.tools))
            discovered_names.update(self.get_tool_names(static_tools))
            tools_by_name = {
                name: tool for name, tool in tools_by_name.items() if name in discovered_names
            }

        return list(tools_by_name.values())

    def get_eligible_tools_with_rules(
        self,
        state: "AgentState",
    ) -> tuple[list[object], dict[str, list[str]]]:
        eligible_tools = self.get_eligible_tools(state, for_prompt=True)
        eligible_tool_names = set(self.get_tool_names(eligible_tools))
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
