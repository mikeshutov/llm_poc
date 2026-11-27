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


def test_read_phase_sees_saved_memory_and_compacted_prior_history(
    update_memory_state,
    recording_tool_repository,
    monkeypatch,
):
    state, old_id = update_memory_state
    reads = []

    def execute(name, **kwargs):
        if name == "update_memory_state":
            return call_tool(name=name, **kwargs)
        assert "Findings" in state.read_working_memory()
        assert recording_tool_repository.compacted_ids == {old_id}
        assert not state.reasoner_message_history
        assert state.result.tool_call_ids == [old_id]  # No current-batch records exist yet.
        reads.append(name)
        return ToolResult(result={"new": True})

    # Discovery is itself serial, so leave only the read and memory update.
    state.node_states.planner.plan.steps = [
        step for step in state.node_states.planner.plan.steps if step.tool != "discover_capabilities"
    ]
    monkeypatch.setattr("agent_runtime.execution.tool_executor.call_tool", execute)

    run_executor(state)

    assert reads == ["web_search"]
    assert [message.name for message in state.reasoner_message_history if isinstance(message, ToolMessage)] == [
        "web_search", "update_memory_state",
    ]


def test_multiple_memory_writes_never_compact_current_batch_results(
    plan_step_factory,
    update_memory_state,
    recording_tool_repository,
):
    state, old_id = update_memory_state
    state.node_states.planner.plan.steps.append(plan_step_factory(
        id="second-memory", tool="update_memory_state", plan="Save again", args={"append": "More findings"},
    ))

    run_executor(state)

    assert recording_tool_repository.compacted_ids == {old_id}
    assert [message.name for message in state.reasoner_message_history if isinstance(message, ToolMessage)] == [
        "web_search", "discover_capabilities", "update_memory_state", "update_memory_state",
    ]


def test_completion_update_cannot_hide_unreviewed_batch_results(
    update_memory_state,
    recording_tool_repository,
):
    state, old_id = update_memory_state
    state.node_states.planner.plan.steps[-1].args["task_completed"] = True

    run_executor(state)

    memory_result = state.gather_tool_results()[-1]
    assert memory_result.status == "error"
    assert "must run alone" in memory_result.result["error"]
    assert not recording_tool_repository.compacted_ids
    assert state.node_states.planner.decision_status != "satisfied"
    assert "Old search results already viewed" in state.reasoner_message_history[1].content


def test_agent_state_condenses_mixed_calls_but_retains_excluded_tools(agent_state_factory, tool_exchange_factory):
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
