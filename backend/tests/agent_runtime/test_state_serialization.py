from dataclasses import dataclass, field, fields
from unittest.mock import Mock

import pytest

from agent_runtime.models.agent_state import AgentState
from agent_runtime.persistence.serialization import serialize_state, deserialize_state, NON_JSON_STATE_FIELDS
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, register_agent_tools
from retrieval.evidence import ToolResult


@dataclass
class ExtendedAgentState(AgentState):
    retained_notes: list[str] = field(default_factory=list)


def test_state_fields_drive_serialization_without_a_parallel_schema(agent_profile_factory):
    state = ExtendedAgentState(agent_profile=agent_profile_factory(), llm=object(), retained_notes=["Keep this finding"])
    data = serialize_state(state)
    expected = {item.name for item in fields(state)} - NON_JSON_STATE_FIELDS
    assert data.keys() == expected | {"agent_tools"}
    assert "agent_profile" in data and "reasoner_message_history" in data
    assert not {"version", "profile", "history"} & data.keys()
    restored = deserialize_state(data, ExtendedAgentState, resolve_tool=GLOBAL_TOOL_REGISTRY.get,
                                 register_profiles=register_agent_tools, llm=object())
    assert restored.retained_notes == ["Keep this finding"]
    restored.retained_notes.clear()
    assert state.retained_notes == data["retained_notes"] == ["Keep this finding"]


def test_live_clients_and_child_executions_are_not_serialized(agent_state_factory):
    state = agent_state_factory(llm=object())
    child = agent_state_factory()
    child.direct_tool_results.append(ToolResult(result=object()))
    state.substates[child.execution.id] = child
    data = serialize_state(state)
    assert not NON_JSON_STATE_FIELDS & data.keys()
    assert data["direct_tool_results"] == []
    assert isinstance(data["agent_profile"]["delegation_args_schema"], str)
    assert all(isinstance(name, str) for name in data["agent_profile"]["tools_by_name"])


@pytest.mark.parametrize("change", ["missing", "unknown"])
def test_invalid_state_fields_fail_explicitly(agent_state_factory, restore_agent_state, change):
    data = serialize_state(agent_state_factory())
    if change == "missing":
        data.pop("evidence_refs")
    else:
        data["unexpected"] = "Do not silently ignore this"
    with pytest.raises(ValueError, match="Invalid state fields"):
        restore_agent_state(data)


def test_excluded_evidence_visibility_roundtrips(agent_state_factory, restore_agent_state):
    state = agent_state_factory()
    state.direct_tool_results = [ToolResult(visible_evidence_ids=value) for value in (None, [], ["selected"])]
    data = serialize_state(state)
    restored = restore_agent_state(data)
    assert [result.visible_evidence_ids for result in restored.direct_tool_results] == [None, [], ["selected"]]


def test_profile_tools_are_resolved_once(agent_state_factory, restore_agent_state):
    tool = GLOBAL_TOOL_REGISTRY.get("math_calculate")
    state = agent_state_factory(profile_overrides={"static_tools": [tool], "can_delegate_agents": False})
    resolve_tool = Mock(wraps=GLOBAL_TOOL_REGISTRY.get)

    restored = restore_agent_state(serialize_state(state), resolve_tool=resolve_tool)

    resolved_names = [call.args[0] for call in resolve_tool.call_args_list]
    assert len(resolved_names) == len(set(resolved_names))
    assert set(resolved_names) == state.agent_profile.tool_names
    assert restored.agent_profile.static_tools == [tool]
