"""Lossless execution snapshots, distinct from bounded/model-facing projections."""
from __future__ import annotations

from dataclasses import fields
from functools import partial
from datetime import date, datetime
from enum import Enum
import json
from typing import TYPE_CHECKING, Any, Callable
from uuid import UUID

from langchain_core.messages import messages_from_dict, messages_to_dict
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from agent_runtime.models.agent_checkpoint import CheckpointState
from agent_runtime.models.agent_execution_context import AgentExecutionContext
from agent_runtime.models.agent_inputs import AgentInputs
from agent_runtime.models.agent_profile import AgentDelegationArgs, AgentProfile
from agent_runtime.models.agent_result import AgentResult
from agent_runtime.models.node_state import AgentNodeStates
from agent_runtime.models.synthesized_result import SynthesisResult
from agent_runtime.persistence.errors import AgentStatePersistenceError
from retrieval.evidence import ToolResult

EXECUTION_SNAPSHOT_VERSION = 1

if TYPE_CHECKING:
    from agent_runtime.models.agent_state import AgentState


def json_value(value: Any) -> Any:
    """Explicit supported JSON conversions; never truncate or stringify unknowns."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Enum):
        return json_value(value.value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, BaseModel):
        return json_value(value.model_dump(mode="python"))
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: json_value(item) for key, item in value.items()}
    raise TypeError(f"Unsupported snapshot value: {type(value).__name__}")


class ProfileSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    configuration: dict[str, Any]
    static_tool_names: list[str]
    resolved_tool_names: list[str]
    delegation_schema: str

    @classmethod
    def capture(cls, profile: AgentProfile) -> ProfileSnapshot:
        configuration = {
            field.name: getattr(profile, field.name) for field in fields(profile)
            if field.init and field.name not in {"static_tools", "delegation_args_schema"}
        }
        # Sets are configuration, not arbitrary output data.
        configuration = {key: sorted(value) if isinstance(value, set) else value
                         for key, value in configuration.items()}
        schema = profile.delegation_args_schema
        return cls(configuration=json_value(configuration),
                   static_tool_names=[tool.name for tool in profile.static_tools],
                   resolved_tool_names=sorted(profile.tools_by_name),
                   delegation_schema=f"{schema.__module__}:{schema.__qualname__}")

    def restore(self, resolve_tool: Callable[[str], Any]) -> AgentProfile:
        schema = AgentDelegationArgs
        if self.delegation_schema != f"{schema.__module__}:{schema.__qualname__}":
            schema = resolve_tool(self.configuration["name"]).args_schema
            if f"{schema.__module__}:{schema.__qualname__}" != self.delegation_schema:
                raise ValueError("Registered agent delegation schema differs from saved schema")
        configuration = TypeAdapter(AgentProfile).validate_python({
            **self.configuration, "static_tools": [resolve_tool(name) for name in self.static_tool_names],
            "delegation_args_schema": schema,
        })
        configuration.tools_by_name = {name: resolve_tool(name) for name in self.resolved_tool_names}
        return configuration


class ExecutionSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = EXECUTION_SNAPSHOT_VERSION
    profile: ProfileSnapshot
    agent_tools: dict[str, ProfileSnapshot] = Field(default_factory=dict)
    inputs: AgentInputs
    execution_context: AgentExecutionContext
    node_states: AgentNodeStates
    result: AgentResult
    reasoner_result: SynthesisResult | None
    history: list[dict[str, Any]]
    checkpoints: CheckpointState
    checkpoint_history_index: int
    evidence_refs: dict[str, str]
    executed_request_signatures: list[str]
    direct_tool_results: list[dict[str, Any]]

    @classmethod
    def capture(cls, state: AgentState) -> dict[str, Any]:
        # Import here to avoid the registry -> discovery -> AgentState cycle.
        from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, AgentTool, available_agent_tools

        agent_tools = {tool.name: tool for tool in available_agent_tools(state)}
        for tool in state.agent_profile.tools_by_name.values():
            target = (getattr(tool, "metadata", None) or {}).get("agent_name")
            if target:
                registered = GLOBAL_TOOL_REGISTRY.get(target, user_id=state.execution_context.user_profile.user_id)
                if not isinstance(registered, AgentTool):
                    raise ValueError(f"Registered executable {target!r} is not an agent tool")
                agent_tools[target] = registered
        snapshot = cls(
            profile=ProfileSnapshot.capture(state.agent_profile),
            agent_tools={name: ProfileSnapshot.capture(tool.agent_profile) for name, tool in agent_tools.items()},
            inputs=state.inputs, execution_context=state.execution_context,
            node_states=state.node_states, result=state.result, reasoner_result=state.reasoner_result,
            history=messages_to_dict(state.reasoner_message_history), checkpoints=state.checkpoints,
            checkpoint_history_index=state.checkpoint_history_index, evidence_refs=state.evidence_refs,
            executed_request_signatures=state.executed_request_signatures,
            direct_tool_results=[{**result.model_dump(mode="python"),
                                  "visible_evidence_ids": result.visible_evidence_ids}
                                 for result in state.direct_tool_results],
        )
        # JSON round-trip also detaches all mutable values and rejects NaN/Infinity.
        return json.loads(json.dumps(json_value(snapshot.model_dump(mode="python")), allow_nan=False))

    def restore(
        self, state_type: type[AgentState], *, resolve_tool: Callable[..., Any],
        llm: Any | None = None, register_profiles: Callable[..., None] | None = None,
    ) -> AgentState:
        if self.version != EXECUTION_SNAPSHOT_VERSION:
            raise AgentStatePersistenceError(f"Unsupported execution snapshot version: {self.version}")
        snapshot = self.model_copy(deep=True)
        if register_profiles is not None:
            resolve_tool = partial(resolve_tool, user_id=snapshot.execution_context.user_profile.user_id)
        restored_agents = [configuration.restore(resolve_tool) for configuration in snapshot.agent_tools.values()]
        if register_profiles is not None:
            register_profiles(restored_agents, user_id=snapshot.execution_context.user_profile.user_id)
        profile = snapshot.profile.restore(resolve_tool)
        state = state_type.new(agent_profile=profile, inputs=snapshot.inputs,
                               execution_context=snapshot.execution_context, llm=llm)
        state.node_states = snapshot.node_states
        state.result = snapshot.result
        state.reasoner_result = snapshot.reasoner_result
        state.reasoner_message_history = messages_from_dict(snapshot.history)
        state.checkpoints = snapshot.checkpoints
        state.checkpoint_history_index = snapshot.checkpoint_history_index
        state.evidence_refs = snapshot.evidence_refs
        state.executed_request_signatures = snapshot.executed_request_signatures
        state.direct_tool_results = [ToolResult.model_validate(result) for result in snapshot.direct_tool_results]
        for name in snapshot.inputs.tool_names:
            resolve_tool(name)
        if snapshot.inputs.discovered_capabilities is not None:
            for tool in snapshot.inputs.discovered_capabilities.tools:
                resolve_tool(tool.name)
        return state
