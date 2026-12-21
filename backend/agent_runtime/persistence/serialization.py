"""Encode AgentState's fields directly, excluding live objects and separate rows."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import MISSING, fields, is_dataclass
from datetime import date, datetime
from enum import Enum
from functools import partial
import json
from typing import TYPE_CHECKING, Any, Callable, get_type_hints
from uuid import UUID

from langchain_core.messages import messages_from_dict, messages_to_dict
from pydantic import BaseModel, TypeAdapter

from agent_runtime.models.agent_profile import AgentDelegationArgs, AgentProfile
from agent_runtime.models.agent_memory_state import AgentMemoryState
from agent_runtime.models.agent_tool_state import AgentToolState
from agent_runtime.tool_manager import ToolManager
from retrieval.evidence import ToolResult

if TYPE_CHECKING:
    from agent_runtime.models.agent_state import AgentState

# Execution/progress have dedicated columns; children have independent rows.
# Model clients are recreated, never stored.
NON_JSON_STATE_FIELDS = frozenset({"execution", "progress", "substates", "llm", "memory", "tool_state"})
MEMORY_STATE_FIELDS = frozenset({
    "checkpoints",
    "checkpoint_history_index",
    "scratchpad",
})
TOOL_STATE_FIELDS = frozenset({
    "completed_tool_call_count",
    "state_update_tool_call_cursor",
    "released_tool_call_ids",
    "direct_tool_results",
    "executed_request_signatures",
})


def _profile_data(profile: AgentProfile) -> dict[str, Any]:
    data = {item.name: getattr(profile, item.name) for item in fields(profile) if item.init}
    data = {key: sorted(value) if isinstance(value, set) else value for key, value in data.items()}
    data["static_tools"] = [tool.name for tool in profile.static_tools]
    data["tools_by_name"] = sorted(profile.tools_by_name)
    schema = profile.delegation_args_schema
    data["delegation_args_schema"] = f"{schema.__module__}:{schema.__qualname__}"
    return data


def _json_value(value: Any) -> Any:
    """Keep complete JSON data; reject unsupported values instead of stringifying."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Enum):
        return _json_value(value.value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, AgentProfile):
        return _json_value(_profile_data(value))
    if isinstance(value, ToolResult):
        return _json_value({**value.model_dump(mode="python"), "visible_evidence_ids": value.visible_evidence_ids})
    if isinstance(value, BaseModel):
        return _json_value(value.model_dump(mode="python"))
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _json_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _json_value(item) for key, item in value.items()}
    raise TypeError(f"Unsupported state value: {type(value).__name__}")


def serialize_state(state: AgentState) -> dict[str, Any]:
    data = {item.name: getattr(state, item.name) for item in fields(state) if item.name not in NON_JSON_STATE_FIELDS}
    data.update({name: getattr(state.memory, name) for name in MEMORY_STATE_FIELDS})
    data.update({
        "completed_tool_call_count": state.tool_state.completed_call_count,
        "state_update_tool_call_cursor": state.tool_state.state_update_cursor,
        "released_tool_call_ids": state.tool_state.released_call_ids,
        "direct_tool_results": state.tool_state.direct_results,
        "executed_request_signatures": state.tool_state.executed_request_signatures,
    })
    data["reasoner_message_history"] = messages_to_dict(state.reasoner_message_history)
    agent_tools = ToolManager().get_agent_tools_for_state(state)
    data["agent_tools"] = {name: tool.agent_profile for name, tool in agent_tools.items()}
    return json.loads(json.dumps(_json_value(data), allow_nan=False))


def _restore_profile(data: dict[str, Any], resolve_tool: Callable[[str], Any]) -> AgentProfile:
    configuration = dict(data)
    tools = {name: resolve_tool(name) for name in configuration.pop("tools_by_name")}
    schema_name = configuration.pop("delegation_args_schema")
    schema = AgentDelegationArgs
    if schema_name != f"{schema.__module__}:{schema.__qualname__}":
        schema = resolve_tool(configuration["name"]).args_schema
        if schema_name != f"{schema.__module__}:{schema.__qualname__}":
            raise ValueError("Registered agent delegation schema differs from saved schema")
    profile = TypeAdapter(AgentProfile).validate_python({
        **configuration, "static_tools": [tools[name] for name in configuration["static_tools"]],
        "delegation_args_schema": schema,
    })
    profile.tools_by_name = tools
    return profile


def deserialize_state(
    data: dict[str, Any], state_type: type[AgentState], *, resolve_tool: Callable[..., Any],
    llm: Any | None = None, register_profiles: Callable[..., None] | None = None,
) -> AgentState:
    data = deepcopy(data)
    agent_tools = data.pop("agent_tools")
    memory_data = data.pop("memory", {})
    # Older snapshots stored a local ev_N -> canonical-ID projection. Local
    # evidence references are no longer part of the state model.
    memory_data.pop("evidence_refs", None)
    data.pop("evidence_refs", None)
    for name in MEMORY_STATE_FIELDS:
        if name in data:
            memory_data[name] = data.pop(name)
    tool_state_data = data.pop("tool_state", {})
    for name in TOOL_STATE_FIELDS:
        if name in data:
            tool_state_data[name] = data.pop(name)
    field_names = {item.name for item in fields(state_type)} - NON_JSON_STATE_FIELDS
    for state_field in fields(state_type):
        if state_field.name not in field_names or state_field.name in data:
            continue
        if state_field.default is not MISSING:
            data[state_field.name] = deepcopy(state_field.default)
        elif state_field.default_factory is not MISSING:
            data[state_field.name] = state_field.default_factory()
    if data.keys() != field_names:
        raise ValueError(f"Invalid state fields: missing={field_names - data.keys()}, unknown={data.keys() - field_names}")
    annotations = get_type_hints(state_type)
    values = {
        name: TypeAdapter(annotations[name]).validate_python(value)
        for name, value in data.items() if name not in {"agent_profile", "reasoner_message_history"}
    }
    if register_profiles is not None:
        resolve_tool = partial(resolve_tool, user_id=values["execution_context"].user_profile.user_id)
    profiles = [_restore_profile(profile, resolve_tool) for profile in agent_tools.values()]
    if register_profiles is not None:
        register_profiles(profiles, user_id=values["execution_context"].user_profile.user_id)
    values["agent_profile"] = _restore_profile(data["agent_profile"], resolve_tool)
    values["reasoner_message_history"] = messages_from_dict(data["reasoner_message_history"])
    state = state_type.new(agent_profile=values["agent_profile"], inputs=values["inputs"],
                           execution_context=values["execution_context"], llm=llm)
    state.memory = TypeAdapter(AgentMemoryState).validate_python(memory_data)
    state.tool_state = TypeAdapter(AgentToolState).validate_python({
        "completed_call_count": tool_state_data.get("completed_tool_call_count", 0),
        "state_update_cursor": tool_state_data.get("state_update_tool_call_cursor", 0),
        "direct_results": tool_state_data.get("direct_tool_results", []),
        "executed_request_signatures": tool_state_data.get("executed_request_signatures", []),
    })
    for name, value in values.items():
        setattr(state, name, value)
    for name in state.inputs.tool_names:
        resolve_tool(name)
    if state.inputs.discovered_capabilities is not None:
        for tool in state.inputs.discovered_capabilities.tools:
            resolve_tool(tool.name)
    return state
