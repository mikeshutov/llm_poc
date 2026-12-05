from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agent_runtime.models.agent_profile import AgentProfile
from uuid import UUID

from retrieval.evidence import ToolResult
from agent_runtime.models.agent_execution_context import AgentExecutionContext
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.orchestrator_result import OrchestratorResult
from capabilities.discovery.models import CapabilityDiscoveryResult
from agent_runtime.models.plan import Plan

@dataclass
class MainState:
    task: str
    execution_context: AgentExecutionContext = field(default_factory=AgentExecutionContext)
    agent_profiles: list[AgentProfile] = field(default_factory=list)
    discovered_capabilities: CapabilityDiscoveryResult | None = None
    discovered_attribute_types: list[str] = field(default_factory=list)
    discovery_query: str = ""
    discovery_query_embedding: list[float] | None = None
    missing_information: list[str] = field(default_factory=list)
    relevant_evidence_ids: list[UUID] = field(default_factory=list)
    plan: Plan | None = None
    main_agent_state: AgentState | None = None
    direct_tool_results: list[ToolResult] = field(default_factory=list)
    result: OrchestratorResult = field(default_factory=OrchestratorResult)
    llm: Any = None

    @classmethod
    def new(
        cls,
        *,
        task: str,
        execution_context: AgentExecutionContext | None = None,
        llm: Any | None = None,
        agent_profiles: list[AgentProfile],
    ) -> "MainState":
        resolved_execution_context = (
            AgentExecutionContext.new()
            if execution_context is None
            else execution_context
        )
        state = cls(
            task=task,
            execution_context=resolved_execution_context,
            agent_profiles=list(agent_profiles),
            llm=llm,
        )
        state.register_tools()
        return state

    def register_tools(self) -> None:
        from capabilities.registry.global_registry import register_agent_tools

        register_agent_tools(self.agent_profiles, user_id=self.execution_context.user_profile.user_id)

    def gather_relevant_evidence_ids(self) -> list[UUID]:
        if self.main_agent_state is None:
            return []
        return list(dict.fromkeys(self.main_agent_state.result.relevant_evidence_ids))

    def gather_tool_call_ids(self) -> list[UUID]:
        if self.main_agent_state is None:
            return []
        return list(dict.fromkeys(self.main_agent_state.result.tool_call_ids))

    def gather_tool_results(self) -> list[ToolResult]:
        gathered: list[ToolResult] = list(self.direct_tool_results)
        if self.main_agent_state is not None:
            gathered.extend(self.main_agent_state.gather_tool_results())
        return gathered

    def gather_used_tools(self) -> list[str]:
        used_tools: list[str] = []
        seen: set[str] = set()
        for tool_result in self.gather_tool_results():
            tool_name = tool_result.tool_name.strip()
            if not tool_name or tool_name in seen:
                continue
            seen.add(tool_name)
            used_tools.append(tool_name)
        return used_tools
