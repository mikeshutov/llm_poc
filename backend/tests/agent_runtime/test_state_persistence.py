
from agent_runtime.constants import NodeName
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage

from agent_runtime.models.agent_checkpoint import Checkpoint
from agent_runtime.models.agent_state import AgentState
from agent_runtime.persistence.errors import AgentStatePersistenceError, AgentStateRevisionConflict
from agent_runtime.persistence.repository import AgentStateRepository
from agent_runtime.persistence.serialization import serialize_state
from agent_runtime.persistence.lifecycle import persisted_operation
from retrieval.evidence import ToolResult
from agent_runtime.context import bind_agent_context
from agent_runtime.execution.tool_executor import execute_agent_tool, execute_step
from capabilities.discovery.models import CapabilityDiscoveryResult
from agents.main.request import TOP_LEVEL_PROFILE
from capabilities.registry.global_registry import register_agent_tools, GLOBAL_TOOL_REGISTRY, REGISTERED_AGENTS
from agent_runtime.models.agent_result import AnswerStatus, ExecutionStatus
from agent_runtime.service import run_request_orchestrator_for_query
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
from agent_runtime.strategies.react.graph import ReactStrategy
from agent_runtime.strategies.react.decision import DecisionResult
from agent_runtime.models.decision import DecisionStatus
from capabilities.tools.workspace.checkpoint import add_checkpoint
from agent_runtime.models.agent_profile import AgentName
from common.config import ANONYMOUS_OWNER


def test_progress_updates_require_an_explicit_message(agent_state_factory):
    state = agent_state_factory()
    with pytest.raises(TypeError):
        state.update_progress(NodeName.REASONER)


def test_state_serialization_roundtrip(execution_state_factory, evidence_factory, restore_agent_state,
                            conversation_message_factory, plan_factory, tool_exchange_factory):
    state = execution_state_factory()
    state.execution_context.conversation_context.messages = [conversation_message_factory(
        visible_evidence_ids=[], message_index=7)]
    state.reasoner_message_history = [
        HumanMessage(content="Question", id="user"),
        *tool_exchange_factory(call_id="c", content='{"evidence": []}',
                               call_overrides={"id": "call"}, result_overrides={"id": "result"}),
    ]
    state.checkpoint_history_index = 3
    state.node_states.planner.plan = plan_factory()
    state.node_states.planner.plan_count = 2
    state.node_states.evaluator.missing_information = ["Need one more source"]
    state.checkpoints.entries.append(Checkpoint(note="Reviewed sources"))
    state.evidence_refs = {"ev_1": str(uuid4())}
    state.executed_request_signatures = ["request-signature"]
    state.direct_tool_results = [ToolResult(result={"text": "x" * 100_000},
                                          evidence=[evidence_factory()], visible_evidence_ids=[])]
    snapshot = serialize_state(state)
    restored = restore_agent_state(snapshot)
    assert restored.reasoner_message_history == state.reasoner_message_history
    assert restored.checkpoint_history_index == 3
    assert restored.node_states == state.node_states
    assert restored.checkpoints == state.checkpoints
    assert restored.direct_tool_results[0].visible_evidence_ids == []
    assert len(restored.direct_tool_results[0].result["text"]) == 100_000
    assert restored.execution_context.conversation_context.messages[0].visible_evidence_ids == []
    assert restored.execution_context.model_config == state.execution_context.model_config
    assert restored.evidence_refs == state.evidence_refs
    assert snapshot["agent_tools"][AgentName.DELEGATE]["name"] == AgentName.DELEGATE
    assert restored.substates == {}
    restored.execution_context.user_profile.display_name = "Changed"
    assert state.execution_context.user_profile.display_name is None
    restored.checkpoints.entries.clear()
    restored.direct_tool_results[0].result.clear()
    assert state.checkpoints.entries and state.direct_tool_results[0].result
    assert not {"llm", "substates", "execution", "progress"} & snapshot.keys()


def test_reload_registers_saved_agent_tool_without_creating_a_child(
    execution_state_factory, user_agent_profile_factory, restore_agent_state, monkeypatch,
):
    state = execution_state_factory(user_id="alice")
    profile = user_agent_profile_factory(name="saved_helper", max_turns=4, planner_instruction="Use saved settings.")
    register_agent_tools([profile], user_id="alice")
    snapshot = serialize_state(state)
    GLOBAL_TOOL_REGISTRY._tools.pop(("alice", profile.name))

    restored = restore_agent_state(snapshot)
    registered = GLOBAL_TOOL_REGISTRY.get(profile.name, user_id="alice")
    assert registered.agent_profile == profile
    assert registered.agent_profile is not profile
    assert restored.substates == {}
    assert restored.execution_context.user_profile.user_id == "alice"

    seen = []
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: lambda child: seen.append(child) or child)
    execute_agent_tool(restored, profile.name, {"task": "Run the saved tool"})

    assert len(seen) == 1
    assert seen[0].agent_profile is registered.agent_profile
    assert seen[0].inputs.task == "Run the saved tool"
    assert restored.substates == {seen[0].execution.id: seen[0]}


def test_repository_revision_and_ownership(execution_state_factory, agent_state_repository_factory):
    state = execution_state_factory()
    child = execution_state_factory(parent=state)
    repository, cursor = agent_state_repository_factory(row={"revision": 1})
    repository.save(state)
    assert state.execution.revision == 1 and child.execution.revision == 0
    assert cursor.execute.call_count == 1
    assert cursor.execute.call_args.args[1][1] == state.execution_context.roundtrip_id
    cursor.fetchone.return_value = {"revision": 2}
    repository.save(state)
    assert state.execution.revision == 2
    assert "AND revision = %s" in cursor.execute.call_args.args[0]
    cursor.fetchone.return_value = None
    with pytest.raises(AgentStateRevisionConflict):
        repository.save(state)
    assert state.execution.revision == 2
    cursor.fetchone.return_value = {"revision": 1}
    repository.save(child)
    assert cursor.execute.call_args.args[1][1:3] == (None, state.execution.id)


@pytest.mark.parametrize("unsupported", [object(), {1: "non-string key"}, float("nan")])
def test_unsupported_snapshot_fails_before_database(agent_state_factory, database_connection_factory, unsupported):
    state = agent_state_factory()
    state.direct_tool_results = [ToolResult(result=unsupported)]
    conn, _ = database_connection_factory()
    with pytest.raises(AgentStatePersistenceError):
        AgentStateRepository(conn).save(state)
    conn.cursor.assert_not_called()


def test_save_failure_prevents_operation(execution_state_factory, record_agent_saves):
    state = execution_state_factory(revision=1)
    operation = Mock()
    record_agent_saves(error=AgentStatePersistenceError("offline"))

    @persisted_operation(NodeName.REASONER)
    def run(state):
        return operation(state)

    with pytest.raises(AgentStatePersistenceError):
        run(state=state)
    operation.assert_not_called()


def test_progress_does_not_advance_cursor(execution_state_factory, record_agent_saves):
    state = execution_state_factory(revision=1, message_cursor=18)
    saves = record_agent_saves()
    state.update_progress(NodeName.EXECUTOR, message="Searching the web")
    assert state.execution.message_cursor == 18
    assert len(saves) == 1
    assert saves[0]["progress_message"] == "Searching the web"


def test_load_tree_is_independent(execution_state_factory,
                                  agent_state_repository_factory, agent_state_row_factory):
    root = execution_state_factory()
    child = execution_state_factory(parent=root)
    grandchild = execution_state_factory(parent=child)
    repository, _ = agent_state_repository_factory(rows=[
        agent_state_row_factory(state, revision=3, message_cursor=12) for state in [grandchild, root, child]
    ])
    loaded = repository.load(root.execution.id, state_type=AgentState,
                             resolve_tool=GLOBAL_TOOL_REGISTRY.get, llm=object())
    assert loaded.substates[child.execution.id].substates[grandchild.execution.id].execution.revision == 3
    assert loaded.execution.message_cursor == 12
    assert loaded.substates[child.execution.id].execution_context is not loaded.execution_context
    assert loaded.substates[child.execution.id].execution is not loaded.execution
    assert loaded.substates[child.execution.id].progress is not loaded.progress


def test_database_error_is_dedicated(execution_state_factory, agent_state_repository_factory):
    state = execution_state_factory()
    repository, cursor = agent_state_repository_factory()
    cursor.execute.side_effect = RuntimeError("connection closed")
    with pytest.raises(AgentStatePersistenceError) as error:
        repository.save(state)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert state.execution.revision == 0


@pytest.mark.parametrize("revision", [0, 3], ids=["insert", "update"])
def test_failed_commit_does_not_advance_revision(
    execution_state_factory, database_connection_factory, monkeypatch, revision,
):
    state = execution_state_factory(revision=revision)
    connection, _ = database_connection_factory(row={"revision": revision + 1})
    connection.__enter__.return_value = connection
    connection.__exit__.side_effect = RuntimeError("commit failed")
    monkeypatch.setattr("agent_runtime.persistence.repository.get_connection", lambda: connection)

    with pytest.raises(AgentStatePersistenceError):
        AgentStateRepository().save(state)

    assert state.execution.revision == revision


@pytest.mark.parametrize("owned", [True, False], ids=["owned", "borrowed"])
@pytest.mark.parametrize("query_fails", [True, False], ids=["query-error", "success"])
def test_repository_connection_ownership(database_connection_factory, monkeypatch, owned, query_fails):
    connection, cursor = database_connection_factory()
    connection.__enter__.return_value = connection
    monkeypatch.setattr("agent_runtime.persistence.repository.get_connection", lambda: connection)
    repository = AgentStateRepository(None if owned else connection)
    if query_fails:
        cursor.execute.side_effect = RuntimeError("query failed")
        with pytest.raises(AgentStatePersistenceError):
            repository.get_state(roundtrip_id=uuid4())
    else:
        assert repository.get_state(roundtrip_id=uuid4()) is None
    if owned:
        connection.__exit__.assert_called_once()
    else:
        connection.__enter__.assert_not_called()
        connection.close.assert_not_called()


@pytest.mark.parametrize("profile", [TOP_LEVEL_PROFILE, *REGISTERED_AGENTS], ids=lambda profile: profile.name)
def test_builtin_profiles_restore_exactly(agent_state_factory, restore_agent_state, profile):
    state = agent_state_factory(profile=profile)
    restored = restore_agent_state(serialize_state(state))
    assert restored.agent_profile.tool_names == profile.tool_names
    assert restored.agent_profile.delegation_args_schema is profile.delegation_args_schema
    assert restored.agent_profile.planner_instruction == profile.planner_instruction


def test_missing_executable_fails_load(execution_state_factory, agent_state_repository_factory):
    state = execution_state_factory()
    snapshot = serialize_state(state)
    snapshot["agent_profile"]["static_tools"] = ["deleted_tool"]
    repository, _ = agent_state_repository_factory(rows=[{"snapshot": snapshot}])
    with pytest.raises(AgentStatePersistenceError):
        repository.load(state.execution.id, state_type=AgentState,
                        resolve_tool=Mock(side_effect=KeyError("deleted_tool")), llm=object())


def test_persistence_error_escapes_tool_error_handler(monkeypatch, plan_step_factory):
    monkeypatch.setattr("agent_runtime.execution.tool_executor.call_tool",
                        Mock(side_effect=AgentStatePersistenceError("offline")))
    with pytest.raises(AgentStatePersistenceError):
        execute_step(plan_step_factory(), tool_results_by_step_id={}, allowed_tool_names=None)


def test_graph_node_failure_keeps_owner_revision_current(execution_state_factory, record_agent_saves):
    owner = execution_state_factory(revision=3)
    saved = record_agent_saves()

    @persisted_operation(NodeName.REASONER)
    def fail(state):
        raise ValueError("provider failed")

    with bind_agent_context(owner), pytest.raises(ValueError):
        fail(replace(owner, execution=replace(owner.execution), progress=replace(owner.progress)))
    assert owner.execution.revision == 5 and owner.execution.status == AgentLifecycleStatus.FAILED
    assert [row["revision"] for row in saved] == [4, 5]


def test_parallel_delegations_have_fresh_identity_cursor_and_independent_saves(
    delegated_agent_state_factory, record_agent_saves, monkeypatch,
):
    parent = delegated_agent_state_factory()
    parent.execution.revision = 1
    parent.execution.message_cursor = 17
    barrier = Barrier(2)
    saved = record_agent_saves()

    def discovery(state, **kwargs):
        assert state.execution.revision == 2  # Pending and discovery boundaries saved first.
        barrier.wait(timeout=5)
        return CapabilityDiscoveryResult()

    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", discovery)
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: lambda state: state)

    def run():
        with bind_agent_context(parent):
            return execute_agent_tool(parent, AgentName.DELEGATE, {"task": "Find sources"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: run(), range(2)))
    assert len(parent.substates) == 2
    assert len({row["id"] for row in saved}) == 2
    assert all((row["parent_state_id"], row["message_cursor"]) == (parent.execution.id, 17) for row in saved)
    assert parent.execution.revision == 1  # No writes to the parent from tool threads.
    assert all(child.execution.status == AgentLifecycleStatus.COMPLETED for child in parent.substates.values())


def test_child_save_failure_prevents_discovery(delegated_agent_state_factory, record_agent_saves, monkeypatch):
    parent = delegated_agent_state_factory()
    parent.execution.revision = 1
    discover = Mock()
    record_agent_saves(error=AgentStatePersistenceError("offline"))
    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", discover)
    with bind_agent_context(parent), pytest.raises(AgentStatePersistenceError):
        execute_agent_tool(parent, AgentName.DELEGATE, {"task": "Find sources"})
    discover.assert_not_called()


def test_request_saves_triggering_cursor_before_execution(request_service_factory):
    harness = request_service_factory(message_cursor=19)
    result = harness.run_agent.return_value

    def run(main):
        assert len(harness.saves) == 1
        assert harness.saves[0]["message_cursor"] == 19
        assert main.main_agent_state.execution.revision == 1
        return result

    harness.run_agent.side_effect = run
    run_request_orchestrator_for_query(str(harness.repository.conversation_id), "Question", user_id=ANONYMOUS_OWNER)
    harness.run_agent.assert_called_once()


def test_request_save_failure_prevents_execution(request_service_factory, record_agent_saves):
    harness = request_service_factory()
    record_agent_saves(error=AgentStatePersistenceError("offline"))
    with pytest.raises(AgentStatePersistenceError):
        run_request_orchestrator_for_query(str(harness.repository.conversation_id), "Question", user_id=ANONYMOUS_OWNER)
    harness.run_agent.assert_not_called()


def test_nested_delegation_records_immediate_parent(delegated_agent_state_factory,
                                                    agent_profile_factory, monkeypatch):
    parent = delegated_agent_state_factory(child_profile=agent_profile_factory(name=AgentName.DELEGATE, can_delegate_agents=True))
    register_agent_tools([agent_profile_factory(name=AgentName.CODING)])
    child_ids = []

    def run(child):
        child_ids.append(child.execution.id)
        if child.agent_name == AgentName.DELEGATE:
            child.inputs.discovered_capabilities = None
            execute_agent_tool(child, AgentName.CODING, {"task": "Small edit"})
        return child

    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: run)
    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery",
                        lambda *args, **kwargs: CapabilityDiscoveryResult())
    with bind_agent_context(parent):
        execute_agent_tool(parent, AgentName.DELEGATE, {"task": "Work"})
    child = parent.substates[child_ids[0]]
    grandchild = child.substates[child_ids[1]]
    assert child.execution.parent_state_id == parent.execution.id
    assert grandchild.execution.parent_state_id == child.execution.id
    assert grandchild.execution.id not in parent.substates


def test_failed_node_persists_safe_failure_progress(execution_state_factory, record_agent_saves):
    state = execution_state_factory(revision=1)
    saves = record_agent_saves()

    @persisted_operation(NodeName.REASONER)
    def fail(state):
        raise ValueError("private provider error; secret arguments")

    with pytest.raises(ValueError):
        fail(state)
    assert saves[-1]["status"] == AgentLifecycleStatus.FAILED
    assert saves[-1]["progress_message"] == "Unable to complete your request"


def test_real_graph_keeps_revision_across_reconstructed_states(
    react_agent_state_factory, plan_factory, record_agent_saves, monkeypatch,
):
    owner = react_agent_state_factory()
    owner.execution.revision = 1
    owner.execution.message_cursor = 9
    record_agent_saves()
    monkeypatch.setattr("agent_runtime.strategies.react.graph.run_decision", lambda *args, **kwargs:
                        DecisionResult(plan=plan_factory(steps=[]), status=DecisionStatus.SATISFIED))
    with bind_agent_context(owner):
        completed = ReactStrategy().run(owner, thread_id="unit-test")
    completed.finish_execution()
    assert completed.execution.revision == 4 and completed.execution.message_cursor == 9
    assert completed.execution is owner.execution
    assert owner.execution.revision == 4  # Reconstructed graph states share this execution's bookkeeping.
    assert completed.execution.status is AgentLifecycleStatus.COMPLETED


def test_successful_checkpoint_saves_snapshot(execution_state_factory, record_agent_saves):
    state = execution_state_factory(revision=1)
    saves = record_agent_saves()
    with bind_agent_context(state):
        add_checkpoint.invoke({"task_completed": True})
    assert saves[-1]["snapshot"]["checkpoints"]["entries"][0]["task_completed"] is True


@pytest.mark.parametrize("answer_status,execution_status,expected", [
    (AnswerStatus.SUCCESS, ExecutionStatus.SUCCESS, AgentLifecycleStatus.COMPLETED),
    (AnswerStatus.FAILED, ExecutionStatus.PENDING, AgentLifecycleStatus.FAILED),
    (AnswerStatus.PENDING, ExecutionStatus.FAILED, AgentLifecycleStatus.FAILED),
])
def test_completion_uses_execution_outcome(agent_state_factory, answer_status, execution_status, expected):
    state = agent_state_factory()
    state.update_progress(NodeName.EXECUTOR, message="Reading records")
    state.result = state.result.copy(answer_status=answer_status, execution_status=execution_status)
    state.finish_execution()
    assert state.execution.status is expected
    assert state.progress.node is None
