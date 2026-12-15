"""Run only against an explicitly configured test database, never DATABASE_URL."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from agent_runtime.persistence.errors import AgentStatePersistenceError, AgentStateRevisionConflict
from agent_runtime.persistence.repository import AgentStateRepository
from conversation.repository.message_repository import MessageRepository
from conversation.models.messages import ConversationMessageKind
from common.config import ROLE_TOOL, ROLE_USER


def test_deterministic_backfill(execution_test_database):
    connection, _, conversation_id, turns = execution_test_database
    rows = connection.execute("SELECT * FROM conversation_message ORDER BY message_index").fetchall()
    assert [(row["content"], row["message_index"], row["sequence"]) for row in rows] == [
        ("first", 0, 0), ("result", 1, 2), ("second", 2, 0)]
    assert all(row["conversation_id"] == conversation_id for row in rows)
    assert connection.execute("SELECT next_message_index FROM conversation").fetchone()["next_message_index"] == 3


def test_concurrent_appends_and_newer_user_in_same_roundtrip(execution_test_database):
    connection, connect, conversation_id, turns = execution_test_database
    barrier = Barrier(2)

    def append(turn):
        with connect() as other:
            repository = MessageRepository(other)
            barrier.wait(timeout=5)
            return [repository.create_message(turn, kind=ConversationMessageKind.TOOL_RESULT, role=ROLE_TOOL) for _ in range(10)]

    with ThreadPoolExecutor(max_workers=2) as pool:
        batches = list(pool.map(append, turns))
    messages = [message for batch in batches for message in batch]
    assert sorted(message.message_index for message in messages) == list(range(3, 23))
    assert [message.sequence for message in batches[0]] == list(range(3, 13))
    assert [message.sequence for message in batches[1]] == list(range(1, 11))
    repository = MessageRepository(connection)
    newer = repository.create_message(turns[0], kind=ConversationMessageKind.USER, role=ROLE_USER)
    assert repository.list_messages(
        conversation_ids=[conversation_id],
        after_message_index=2,
        role=ROLE_USER,
    ) == [newer]
    assert repository.get_triggering_message_index(turns[0]) == 0


def test_state_ownership_independent_saves_and_deletion_cascade(
    execution_test_database, execution_state_factory, execution_context_factory,
):
    connection, _, conversation_id, turns = execution_test_database
    repository = AgentStateRepository(connection)
    context = execution_context_factory(conversation_id=str(conversation_id), roundtrip_id=turns[0])
    root = execution_state_factory(execution_context=context)
    repository.save(root)
    lifecycle_logs = connection.execute(
        "SELECT event_type, payload FROM node_log WHERE scope_type = 'roundtrip' AND scope_id = %s",
        (turns[0],),
    ).fetchall()
    assert len(lifecycle_logs) == 1
    assert lifecycle_logs[0]["event_type"] == "lifecycle"
    assert lifecycle_logs[0]["payload"]["status"] == root.execution.status.value
    child = execution_state_factory(parent=root)
    repository.save(child)
    grandchild = execution_state_factory(parent=child)
    repository.save(grandchild)
    child.inputs.task = "Not saved"
    repository.save(root)
    stored = connection.execute("SELECT * FROM agent_state WHERE id = %s", (child.execution.id,)).fetchone()
    assert stored["revision"] == 1 and stored["roundtrip_id"] is None
    assert stored["snapshot"]["inputs"]["task"] != child.inputs.task
    assert repository.get_state(roundtrip_id=turns[0])["id"] == root.execution.id
    with pytest.raises(AgentStatePersistenceError):
        repository.save(execution_state_factory(execution_context=context))
    connection.execute("DELETE FROM conversation_roundtrip WHERE id = %s", (turns[0],))
    assert connection.execute("SELECT COUNT(*) AS count FROM agent_state").fetchone()["count"] == 0


def test_concurrent_stale_revision_is_rejected(execution_test_database, execution_state_factory, execution_context_factory):
    connection, connect, conversation_id, turns = execution_test_database
    state = execution_state_factory(execution_context=execution_context_factory(
        conversation_id=str(conversation_id), roundtrip_id=turns[0]))
    AgentStateRepository(connection).save(state)
    writers = [replace(state, execution=replace(state.execution), progress=replace(state.progress)) for _ in range(2)]
    barrier = Barrier(2)

    def save(writer):
        with connect() as other:
            barrier.wait(timeout=5)
            try:
                AgentStateRepository(other).save(writer)
                return "saved"
            except AgentStateRevisionConflict:
                return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(save, writers)) == ["conflict", "saved"]
