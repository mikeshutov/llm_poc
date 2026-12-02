from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from agent_runtime.execution.message_history import append_execution_messages
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY
from retrieval.evidence import ToolResult


def test_appending_results_does_not_itself_compact_history(plan_factory, plan_step_factory, agent_state_factory):
    plan = plan_factory(steps=[
        plan_step_factory(id="search", tool="web_search", plan="Search", args={}),
        plan_step_factory(id="write", tool="workspace_file_write", plan="Write", args={}),
    ])
    state = agent_state_factory(plan=plan)
    state.direct_tool_results = [
        ToolResult(tool_name=step.tool, plan_step_id=step.db_id, result={"ok": True}) for step in plan.steps
    ]
    append_execution_messages(state)
    assert [message.name for message in state.reasoner_message_history if isinstance(message, ToolMessage)] == [
        "web_search", "workspace_file_write",
    ]


def test_agent_state_condenses_mixed_calls_but_retains_noncompactable_tools(agent_state_factory, tool_exchange_factory):
    persistent = StructuredTool.from_function(
        lambda: None, name="persistent_tool", description="Retained context", metadata={"compactable": False},
    )
    GLOBAL_TOOL_REGISTRY.register(persistent)
    state = agent_state_factory()
    user = HumanMessage(content="Find an answer")
    assistant = AIMessage(content="", tool_calls=[
        {"id": "search", "name": "web_search", "args": {}},
        {"id": "discover", "name": "discover_capabilities", "args": {}},
    ])
    discovery_result = ToolMessage(content="Tools", tool_call_id="discover", name="discover_capabilities")
    saved_call, saved_result = tool_exchange_factory(tool="persistent_tool", call_id="saved", content="Saved")
    state.reasoner_message_history = [
        user, assistant, ToolMessage(content="Results", tool_call_id="search", name="web_search"),
        discovery_result, saved_call, saved_result,
    ]
    history = state.reasoner_message_history
    state.condense_reasoner_history([])
    assert state.reasoner_message_history is history
    assert history[0] is user
    assert [call["id"] for call in history[1].tool_calls] == ["discover"]
    assert [call["id"] for call in assistant.tool_calls] == ["search", "discover"]
    assert history[2:] == [discovery_result, saved_call, saved_result]


def test_compaction_marks_only_the_current_runs_recorded_results(
    agent_state_factory, recording_tool_repository, plan_step_factory, tool_exchange_factory,
):
    state = agent_state_factory()
    state.execution_context.roundtrip_id = uuid4()
    step = plan_step_factory(tool="web_search")
    own_id = recording_tool_repository.append_tool_call(
        state.execution_context.roundtrip_id, None, step,
        output_payload=ToolResult(tool_name="web_search", plan_step_id=step.db_id),
    )
    other_id = recording_tool_repository.append_tool_call(
        state.execution_context.roundtrip_id, None, plan_step_factory(tool="web_search"),
        output_payload=ToolResult(tool_name="web_search"),
    )
    state.result = state.result.with_recorded_tool_call(own_id)
    state.reasoner_message_history = list(tool_exchange_factory(tool="web_search"))
    state.condense_reasoner_history(state.gather_tool_results())
    assert recording_tool_repository.compacted_ids == {own_id}
    assert other_id not in recording_tool_repository.compacted_ids
    assert state.reasoner_message_history == []
