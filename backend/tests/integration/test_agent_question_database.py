"""Opt-in checks using only AGENT_STATE_TEST_DATABASE_URL and an isolated schema."""
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
from agent_runtime.models.agent_question import AgentQuestionStatus
from agent_runtime.models.agent_question import AgentQuestionUpdate
from agent_runtime.persistence.question_repository import AgentQuestionRepository
from agent_runtime.persistence.repository import AgentStateRepository


def test_questions_are_owned_by_their_agent_state_and_survive_snapshot_saves(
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
    first = questions.create_question(root.execution.id, "Which format?", choices=["CSV", "JSON"])
    second = questions.create_question(root.execution.id, "Which period?")
    third = questions.create_question(child.execution.id, "Which source?")
    questions.create_question(other.execution.id, "Unrelated turn")
    assert {item.id for item in questions.search_questions(agent_state_id=root.execution.id, status=AgentQuestionStatus.PENDING)} == {first.id, second.id}
    assert [item.id for item in questions.search_questions(agent_state_id=child.execution.id, status=AgentQuestionStatus.PENDING)] == [third.id]
    questions.update_questions([AgentQuestionUpdate(
        question_id=first.id,
        status=AgentQuestionStatus.ANSWERED,
        answer="CSV",
    )])
    questions.cancel(second.id)
    root.execution.status = AgentLifecycleStatus.WAITING_FOR_INPUT
    root.progress.node = None
    states.save(root)
    assert questions.get_question(first.id).answer == "CSV"
    assert questions.search_questions(agent_state_id=root.execution.id, status=AgentQuestionStatus.PENDING) == []
    assert [item.id for item in questions.search_questions(agent_state_id=child.execution.id, status=AgentQuestionStatus.PENDING)] == [third.id]
    stored = connection.execute("SELECT * FROM agent_state WHERE id = %s", (root.execution.id,)).fetchone()
    assert stored["message_cursor"] == root.execution.message_cursor
    assert stored["status"] == AgentLifecycleStatus.WAITING_FOR_INPUT
    assert "questions" not in stored["snapshot"]
    connection.execute("DELETE FROM conversation_roundtrip WHERE id = %s", (turns[0],))
    assert questions.get_question(first.id) is None and questions.get_question(third.id) is None
    assert len(questions.search_questions(agent_state_id=other.execution.id, status=AgentQuestionStatus.PENDING)) == 1
