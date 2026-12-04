"""Opt-in checks using only AGENT_STATE_TEST_DATABASE_URL and an isolated schema."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import uuid4

import pytest

from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus, ProgressPhase
from agent_runtime.models.agent_question import AgentQuestionStatus
from agent_runtime.persistence.errors import AgentQuestionConflict
from agent_runtime.persistence.question_repository import AgentQuestionRepository
from agent_runtime.persistence.repository import AgentStateRepository
from conversation.models.conversation_models import ConversationMessageKind
from conversation.repository.conversation_repository import ConversationRepository
from common.config import ROLE_USER


def test_questions_follow_execution_tree_and_survive_snapshot_saves(
    execution_test_database, persisted_execution_tree, execution_state_factory, execution_context_factory,
):
    connection, _, conversation_id, turns = execution_test_database
    root, child, grandchild = persisted_execution_tree
    questions = AgentQuestionRepository(connection)
    states = AgentStateRepository(connection)
    other = execution_state_factory(execution_context=execution_context_factory(
        conversation_id=str(conversation_id), roundtrip_id=turns[1],
    ))
    states.save(other)
    request_id = uuid4()
    first = questions.create(child.execution.id, "Which format?", choices=["CSV", "JSON"], request_id=request_id)
    second = questions.create(child.execution.id, "Which period?", request_id=request_id)
    third = questions.create(grandchild.execution.id, "Which source?")
    questions.create(other.execution.id, "Unrelated turn")
    assert {item.id for item in questions.list_pending(root.execution.id)} == {first.id, second.id, third.id}
    assert questions.list_pending(child.execution.id) == []  # Conversation queries must start at a root.
    assert questions.get(first.id).request_id == questions.get(second.id).request_id
    questions.answer(first.id, "CSV")
    questions.cancel(second.id)
    root.execution.status = AgentLifecycleStatus.WAITING_FOR_INPUT
    root.progress.phase = ProgressPhase.WAITING_FOR_INPUT
    states.save(root)
    assert questions.get(first.id).answer == "CSV"
    assert [item.id for item in questions.list_pending(root.execution.id)] == [third.id]
    stored = connection.execute("SELECT * FROM agent_state WHERE id = %s", (root.execution.id,)).fetchone()
    assert stored["message_cursor"] == root.execution.message_cursor
    assert stored["status"] == AgentLifecycleStatus.WAITING_FOR_INPUT
    assert "questions" not in stored["snapshot"]
    connection.execute("DELETE FROM conversation_roundtrip WHERE id = %s", (turns[0],))
    assert questions.get(first.id) is None and questions.get(third.id) is None
    assert len(questions.list_pending(other.execution.id)) == 1


def test_question_answers_cannot_overwrite_another_reply(execution_test_database, persisted_execution_tree):
    connection, connect, _, _ = execution_test_database
    root, _, _ = persisted_execution_tree
    question = AgentQuestionRepository(connection).create(root.execution.id, "Which format?")
    barrier = Barrier(2)

    def answer(text):
        with connect() as other:
            repository = AgentQuestionRepository(other)
            barrier.wait(timeout=5)
            try:
                repository.answer(question.id, text)
                return AgentQuestionStatus.ANSWERED
            except AgentQuestionConflict:
                return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(answer, ["CSV", "JSON"]))
    assert results.count(AgentQuestionStatus.ANSWERED) == 1 and results.count(None) == 1
    assert AgentQuestionRepository(connection).get(question.id).answer in {"CSV", "JSON"}


def test_linked_answers_require_a_user_message_in_the_owning_conversation(
    execution_test_database, persisted_execution_tree,
):
    connection, _, _, turns = execution_test_database
    root, _, grandchild = persisted_execution_tree
    questions = AgentQuestionRepository(connection)
    question = questions.create(grandchild.execution.id, "Which source?")
    tool_message_id = connection.execute(
        "SELECT id FROM conversation_message WHERE role <> %s LIMIT 1", (ROLE_USER,),
    ).fetchone()["id"]
    with pytest.raises(AgentQuestionConflict):
        questions.answer(question.id, "CSV", answer_message_id=tool_message_id)
    other_conversation, other_turn = uuid4(), uuid4()
    connection.execute("INSERT INTO conversation(id) VALUES (%s)", (other_conversation,))
    connection.execute("INSERT INTO conversation_roundtrip(id, conversation_id, message_index) VALUES (%s, %s, 0)",
                       (other_turn, other_conversation))
    other_reply = ConversationRepository(connection).append_message(
        other_turn, kind=ConversationMessageKind.USER, role=ROLE_USER, content="Unrelated reply",
    )
    with pytest.raises(AgentQuestionConflict):
        questions.answer(question.id, "CSV", answer_message_id=other_reply.id)
    assert questions.get(question.id).status == AgentQuestionStatus.PENDING
    reply = ConversationRepository(connection).append_message(
        turns[0], kind=ConversationMessageKind.USER, role=ROLE_USER, content="CSV",
    )
    answered = questions.answer(question.id, "CSV", answer_message_id=reply.id)
    assert answered.answer_message_id == reply.id
    assert connection.execute("SELECT message_cursor FROM agent_state WHERE id = %s", (root.execution.id,)).fetchone()["message_cursor"] == root.execution.message_cursor
    connection.execute("DELETE FROM conversation_message WHERE id = %s", (reply.id,))
    assert questions.get(question.id).answer == "CSV"
    assert questions.get(question.id).answer_message_id is None
