from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_runtime.models.agent_checkpoint import Checkpoint
from agent_runtime.models.agent_state import AgentState
from agent_runtime.persistence.errors import AgentStatePersistenceError, AgentStateRevisionConflict
from agent_runtime.persistence.repository import AgentStateRepository
from agent_runtime.persistence.snapshot import ExecutionSnapshot
from agent_runtime.persistence.lifecycle import persisted_operation
from retrieval.evidence import ToolResult
from agent_runtime.context import bind_agent_context
from agent_runtime.execution.tool_executor import execute_agent_tool, execute_step
from capabilities.discovery.models import CapabilityDiscoveryResult
from agents.main.request import TOP_LEVEL_PROFILE
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, REGISTERED_AGENTS, register_default_tools
from agent_runtime.models.agent_result import AgentResult
from agent_runtime.models.orchestrator_result import OrchestratorResult
from agent_runtime.service import run_request_orchestrator_for_query
from llm.conversation_model_config import ConversationModelConfig
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus, ProgressPhase, PROGRESS_MESSAGES
from agent_runtime.strategies.react.graph import ReactStrategy
from agent_runtime.strategies.react.decision import DecisionResult
from agent_runtime.models.decision import DecisionStatus
from capabilities.adapters.workspace.checkpoint import add_checkpoint
from agent_runtime.models.agent_profile import AgentName
from capabilities.registry.constants import TOOL_NAME_GENERIC_WEB_SEARCH


def test_all_progress_phases_have_centralized_messages():
    assert set(PROGRESS_MESSAGES) == set(ProgressPhase)


def test_snapshot_roundtrip(agent_state_factory, execution_context_factory, evidence_factory,
                            conversation_message_factory, plan_factory):
    state = agent_state_factory(execution_context=execution_context_factory(
        conversation_id=str(uuid4()), roundtrip_id=uuid4()))
    state.execution_context.conversation_context.messages = [conversation_message_factory(
        visible_evidence_ids=[], message_index=7)]
    state.reasoner_message_history = [
        HumanMessage(content="Question", id="user"),
        AIMessage(content="", id="call", tool_calls=[{"id": "c", "name": TOOL_NAME_GENERIC_WEB_SEARCH, "args": {}}]),
        ToolMessage(content='{"evidence": []}', id="result", tool_call_id="c"),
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
    state.available_agent_states = {AgentName.DELEGATE: agent_state_factory()}
    snapshot = ExecutionSnapshot.capture(state)
    restored = ExecutionSnapshot.model_validate(snapshot).restore(
        AgentState, resolve_tool=lambda name: Mock(name=name), llm=object())
    assert restored.reasoner_message_history == state.reasoner_message_history
    assert restored.checkpoint_history_index == 3
    assert restored.node_states == state.node_states
    assert restored.checkpoints == state.checkpoints
    assert restored.direct_tool_results[0].visible_evidence_ids == []
    assert len(restored.direct_tool_results[0].result["text"]) == 100_000
    assert restored.execution_context.conversation_context.messages[0].visible_evidence_ids == []
    assert restored.execution_context.model_config == state.execution_context.model_config
    assert restored.evidence_refs == state.evidence_refs
    restored.checkpoints.entries.clear()
    restored.direct_tool_results[0].result.clear()
    assert state.checkpoints.entries and state.direct_tool_results[0].result
    assert "llm" not in snapshot and "substates" not in snapshot


def test_repository_revision_and_ownership(agent_state_factory, execution_context_factory,
                                           database_connection_factory):
    state = agent_state_factory(execution_context=execution_context_factory(roundtrip_id=uuid4()))
    child = agent_state_factory()
    child.parent_state_id = state.execution_id
    state.substates[child.execution_id] = child
    conn, cursor = database_connection_factory(row={"revision": 1})
    repository = AgentStateRepository(conn)
    repository.save(state)
    assert state.revision == 1 and child.revision == 0
    assert cursor.execute.call_count == 1
    assert cursor.execute.call_args.args[1][1] == state.execution_context.roundtrip_id
    cursor.fetchone.return_value = {"revision": 2}
    repository.save(state)
    assert state.revision == 2
    assert "AND revision = %s" in cursor.execute.call_args.args[0]
    cursor.fetchone.return_value = None
    with pytest.raises(AgentStateRevisionConflict):
        repository.save(state)
    assert state.revision == 2
    cursor.fetchone.return_value = {"revision": 1}
    repository.save(child)
    assert cursor.execute.call_args.args[1][1:3] == (None, state.execution_id)


@pytest.mark.parametrize("unsupported", [object(), {1: "non-string key"}, float("nan")])
def test_unsupported_snapshot_fails_before_database(agent_state_factory, database_connection_factory, unsupported):
    state = agent_state_factory()
    state.direct_tool_results = [ToolResult(result=unsupported)]
    conn, _ = database_connection_factory()
    with pytest.raises(AgentStatePersistenceError):
        AgentStateRepository(conn).save(state)
    conn.cursor.assert_not_called()


def test_save_failure_prevents_operation(agent_state_factory, monkeypatch):
    state = agent_state_factory()
    state.revision = 1
    operation = Mock()
    monkeypatch.setattr(AgentState, "save_state", Mock(side_effect=AgentStatePersistenceError("offline")))

    @persisted_operation(ProgressPhase.REASONING)
    def run(state):
        return operation(state)

    with pytest.raises(AgentStatePersistenceError):
        run(state=state)
    operation.assert_not_called()


def test_progress_does_not_advance_cursor(agent_state_factory, monkeypatch):
    state = agent_state_factory()
    state.message_cursor = 18
    state.revision = 1
    save = Mock()
    monkeypatch.setattr(state, "save_state", save)
    state.update_progress(ProgressPhase.SEARCH)
    assert state.message_cursor == 18
    save.assert_called_once()


def test_load_tree_is_independent(agent_state_factory, execution_context_factory,
                                  agent_state_repository_factory, agent_state_row_factory):
    root = agent_state_factory(execution_context=execution_context_factory(roundtrip_id=uuid4()))
    child = agent_state_factory()
    child.parent_state_id = root.execution_id
    grandchild = agent_state_factory()
    grandchild.parent_state_id = child.execution_id
    repository, _ = agent_state_repository_factory(rows=[
        agent_state_row_factory(state, revision=3, message_cursor=12) for state in [grandchild, root, child]
    ])
    loaded = repository.load(root.execution_id, state_type=AgentState,
                             resolve_tool=lambda name: Mock(name=name), llm=object())
    assert loaded.substates[child.execution_id].substates[grandchild.execution_id].revision == 3
    assert loaded.message_cursor == 12
    assert loaded.substates[child.execution_id].execution_context is not loaded.execution_context


def test_database_error_is_dedicated(agent_state_factory, execution_context_factory, database_connection_factory):
    state = agent_state_factory(execution_context=execution_context_factory(roundtrip_id=uuid4()))
    conn, cursor = database_connection_factory()
    cursor.execute.side_effect = RuntimeError("connection closed")
    with pytest.raises(AgentStatePersistenceError) as error:
        AgentStateRepository(conn).save(state)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert state.revision == 0


def test_builtin_profiles_restore_exactly(agent_state_factory):
    register_default_tools()
    for profile in [TOP_LEVEL_PROFILE, *REGISTERED_AGENTS]:
        state = agent_state_factory(profile=profile)
        restored = ExecutionSnapshot.model_validate(ExecutionSnapshot.capture(state)).restore(
            AgentState, resolve_tool=GLOBAL_TOOL_REGISTRY.get, llm=object())
        assert restored.agent_profile.tool_names == profile.tool_names
        assert restored.agent_profile.delegation_args_schema is profile.delegation_args_schema
        assert restored.agent_profile.planner_instruction == profile.planner_instruction


def test_missing_executable_fails_load(agent_state_factory, database_connection_factory, execution_context_factory):
    state = agent_state_factory(execution_context=execution_context_factory(roundtrip_id=uuid4()))
    snapshot = ExecutionSnapshot.capture(state)
    snapshot["profile"]["static_tool_names"] = ["deleted_tool"]
    conn, _ = database_connection_factory(rows=[{"snapshot": snapshot}])
    with pytest.raises(AgentStatePersistenceError):
        AgentStateRepository(conn).load(state.execution_id, state_type=AgentState,
                                        resolve_tool=Mock(side_effect=KeyError("deleted_tool")), llm=object())


def test_persistence_error_escapes_tool_error_handler(monkeypatch, plan_step_factory):
    monkeypatch.setattr("agent_runtime.execution.tool_executor.call_tool",
                        Mock(side_effect=AgentStatePersistenceError("offline")))
    with pytest.raises(AgentStatePersistenceError):
        execute_step(plan_step_factory(), tool_results_by_step_id={}, allowed_tool_names=None)


def test_graph_node_failure_keeps_owner_revision_current(agent_state_factory, monkeypatch):
    owner = agent_state_factory()
    owner.revision = 3
    saved = []

    def save(state):
        saved.append(state.revision)
        state.revision += 1

    monkeypatch.setattr(AgentState, "save_state", save)

    @persisted_operation(ProgressPhase.REASONING)
    def fail(state):
        raise ValueError("provider failed")

    with bind_agent_context(owner), pytest.raises(ValueError):
        fail(replace(owner))
    assert owner.revision == 5 and owner.status == AgentLifecycleStatus.FAILED
    assert saved == [3, 4]


def test_parallel_delegations_have_fresh_identity_cursor_and_independent_saves(
    delegated_agent_state_factory, monkeypatch,
):
    parent = delegated_agent_state_factory()
    parent.revision = 1
    parent.message_cursor = 17
    barrier = Barrier(2)
    saved = []

    def save(state):
        state.revision += 1
        saved.append((state.execution_id, state.parent_state_id, state.message_cursor))

    def discovery(state, **kwargs):
        assert state.revision == 2  # Pending and discovery boundaries saved first.
        barrier.wait(timeout=5)
        return CapabilityDiscoveryResult()

    monkeypatch.setattr(AgentState, "save_state", save)
    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", discovery)
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: lambda state: state)

    def run():
        with bind_agent_context(parent):
            return execute_agent_tool(parent, AgentName.DELEGATE, {"task": "Find sources"})

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: run(), range(2)))
    assert len(parent.substates) == 2
    assert len({entry[0] for entry in saved}) == 2
    assert all(entry[1:] == (parent.execution_id, 17) for entry in saved)
    assert parent.revision == 1  # No writes to the parent from tool threads.
    assert all(child.status == AgentLifecycleStatus.COMPLETED for child in parent.substates.values())


def test_child_save_failure_prevents_discovery(delegated_agent_state_factory, monkeypatch):
    parent = delegated_agent_state_factory()
    parent.revision = 1
    discover = Mock()
    monkeypatch.setattr(AgentState, "save_state", Mock(side_effect=AgentStatePersistenceError("offline")))
    monkeypatch.setattr("agent_runtime.execution.tool_executor.capability_discovery", discover)
    with bind_agent_context(parent), pytest.raises(AgentStatePersistenceError):
        execute_agent_tool(parent, AgentName.DELEGATE, {"task": "Find sources"})
    discover.assert_not_called()


def test_request_saves_triggering_cursor_before_execution(
    request_conversation_repository_factory, conversation_model_config_repository_factory,
    agent_state_factory, main_state_factory, monkeypatch,
):
    repository = request_conversation_repository_factory()
    main = main_state_factory()
    state = agent_state_factory()
    events = []
    monkeypatch.setattr(repository, "get_triggering_message_index", lambda identifier: 19)
    monkeypatch.setattr("agent_runtime.service.get_conversation_repo", lambda: repository)
    monkeypatch.setattr("agent_runtime.service.get_conversation_model_config_repo", lambda:
                        conversation_model_config_repository_factory(ConversationModelConfig.build_default(),
                                                                      repository.conversation_id))
    monkeypatch.setattr("agent_runtime.service.build_roundtrip_context", lambda *args, **kwargs:
                        state.execution_context.conversation_context)
    monkeypatch.setattr("agent_runtime.service.build_user_profile", lambda **kwargs:
                        state.execution_context.user_profile)
    monkeypatch.setattr("agent_runtime.service.MainState.new", lambda **kwargs: main)
    monkeypatch.setattr("agent_runtime.service.initialize_request_agent_state", lambda main: state)
    monkeypatch.setattr(state, "save_state", lambda: events.append(("save", state.message_cursor)))

    def run(main):
        events.append(("run", state.message_cursor))
        return OrchestratorResult(agent_result=AgentResult(), answer=["done"])

    monkeypatch.setattr("agent_runtime.service.run_agent", run)
    run_request_orchestrator_for_query(str(repository.conversation_id), "Question", user_id="anonymous")
    assert events == [("save", 19), ("run", 19)]


def test_nested_delegation_records_immediate_parent(delegated_agent_state_factory, agent_state_factory,
                                                    agent_profile_factory, monkeypatch):
    parent = delegated_agent_state_factory(child_profile=agent_profile_factory(name=AgentName.DELEGATE, can_delegate_agents=True))
    nested_template = agent_state_factory(profile_overrides={"name": AgentName.CODING})
    parent.available_agent_states[AgentName.CODING] = nested_template
    child_ids = []

    def run(child):
        child_ids.append(child.execution_id)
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
    assert child.parent_state_id == parent.execution_id
    assert grandchild.parent_state_id == child.execution_id
    assert grandchild.execution_id not in parent.substates


def test_failed_node_persists_safe_failure_progress(agent_state_factory, monkeypatch):
    state = agent_state_factory()
    state.revision = 1
    saves = []
    monkeypatch.setattr(AgentState, "save_state", lambda item: saves.append(
        (item.status, item.progress_message)))

    @persisted_operation(ProgressPhase.REASONING)
    def fail(state):
        raise ValueError("private provider error; secret arguments")

    with pytest.raises(ValueError):
        fail(state)
    assert saves[-1] == (AgentLifecycleStatus.FAILED, PROGRESS_MESSAGES[ProgressPhase.FAILED])


def test_real_graph_keeps_revision_across_reconstructed_states(react_agent_state_factory, plan_factory, monkeypatch):
    owner = react_agent_state_factory()
    owner.revision = 1
    owner.message_cursor = 9
    revision = 1

    def save(state):
        nonlocal revision
        assert state.revision == revision
        revision += 1
        state.revision = revision

    monkeypatch.setattr(AgentState, "save_state", save)
    monkeypatch.setattr("agent_runtime.strategies.react.graph.run_decision", lambda *args, **kwargs:
                        DecisionResult(plan=plan_factory(steps=[]), status=DecisionStatus.SATISFIED))
    with bind_agent_context(owner):
        completed = ReactStrategy().run(owner, thread_id="unit-test")
    completed.finish_execution()
    assert completed.revision == 4 and completed.message_cursor == 9
    assert owner.revision == 3
    assert completed.status is AgentLifecycleStatus.COMPLETED


def test_successful_checkpoint_saves_snapshot(agent_state_factory, monkeypatch):
    state = agent_state_factory()
    state.revision = 1
    snapshots = []
    monkeypatch.setattr(AgentState, "save_state", lambda item: snapshots.append(ExecutionSnapshot.capture(item)))
    with bind_agent_context(state):
        add_checkpoint.invoke({"task_completed": True})
    assert snapshots[-1]["checkpoints"]["entries"][0]["task_completed"] is True
