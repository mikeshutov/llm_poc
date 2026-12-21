from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
from agent_runtime.models.agent_question import (
    AgentQuestion,
    AgentQuestionRequest,
    AgentQuestionStatus,
    AgentQuestionUpdate,
)
from agent_runtime.context import bind_agent_context
from agent_runtime.persistence.errors import AgentQuestionConflict, AgentQuestionPersistenceError
from agent_runtime.persistence.question_repository import AgentQuestionRepository
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY


def test_questions_tool_updates_active_state_not_repository_row(
    execution_state_factory, monkeypatch,
):
    from capabilities.tools.questions.ask_questions import ASK_QUESTIONS_TOOL

    state = execution_state_factory()
    state.execution_context.allow_questions = True
    state.execution_context.roundtrip_id = uuid4()
    state.save_state = lambda: None
    question = AgentQuestion(agent_state_id=state.execution.id, question="Which format?")
    repository = type("QuestionRepository", (), {
        "create_question": lambda self, *args, **kwargs: question,
    })()
    monkeypatch.setattr(
        "capabilities.tools.questions.ask_questions.AgentStateRepository.get_state",
        lambda self, **kwargs: {"id": state.execution.id},
    )
    monkeypatch.setattr(
        "capabilities.tools.questions.ask_questions.AgentQuestionRepository",
        lambda: repository,
    )

    with bind_agent_context(state):
        result = ASK_QUESTIONS_TOOL.invoke({
            "questions": [AgentQuestionRequest(question="Which format?").model_dump()],
        })

    assert result.questions == [question]
    assert state.execution.status == AgentLifecycleStatus.WAITING_FOR_INPUT


def test_question_defaults_and_serialization():
    owner = uuid4()
    question = AgentQuestion(agent_state_id=owner, question=" Which format? ", choices=[" CSV ", "JSON"])
    restored = AgentQuestion.model_validate_json(question.model_dump_json())
    assert restored == question
    assert question.question == "Which format?" and question.choices == ["CSV", "JSON"]
    assert question.status == AgentQuestionStatus.PENDING
    assert question.answer is None and question.answer_message_id is None
    assert question.answered_at is None


def test_question_migration_matches_typed_statuses_and_ownership():
    migration_root = Path(__file__).parents[2] / "db/migrations"
    sql = (migration_root / "036_agent_questions.sql").read_text() + (migration_root / "038_waiting_for_input_roundtrip.sql").read_text()
    for status in (*AgentLifecycleStatus, *AgentQuestionStatus):
        assert f"'{status.value}'" in sql
    assert "agent_state_id UUID NOT NULL REFERENCES agent_state(id) ON DELETE CASCADE" in sql
    assert "answer_message_id UUID REFERENCES conversation_message(id) ON DELETE SET NULL" in sql
    assert "DROP CONSTRAINT agent_state_status_check" in sql


def test_update_progress_can_set_status_and_default_progress(execution_state_factory):
    state = execution_state_factory()

    state.update_progress(None, status=AgentLifecycleStatus.WAITING_FOR_INPUT)

    assert state.execution.status == AgentLifecycleStatus.WAITING_FOR_INPUT
    assert state.progress.node is None
    assert state.progress.message == "Waiting for your answer"


@pytest.mark.parametrize("overrides", [
    {"question": " "}, {"choices": []}, {"choices": [" "]},
    {"answer": "Not answered yet"}, {"answer_message_id": uuid4()},
    {"status": AgentQuestionStatus.ANSWERED},
    {"status": AgentQuestionStatus.ANSWERED, "answer": "CSV"},
    {"status": AgentQuestionStatus.ANSWERED, "answer": " ", "answered_at": datetime.now(timezone.utc)},
    {"status": AgentQuestionStatus.PROCESSED},
    {"status": AgentQuestionStatus.PROCESSED, "answer": "CSV"},
    {"status": AgentQuestionStatus.CANCELLED, "answered_at": datetime.now(timezone.utc)},
])
def test_invalid_questions_are_rejected(overrides):
    with pytest.raises(ValidationError):
        AgentQuestion.model_validate({"agent_state_id": uuid4(), "question": "Which format?", **overrides})


def test_create_question(agent_question_factory, agent_question_repository_factory):
    question = agent_question_factory(choices=["CSV", "JSON"])
    repository, cursor = agent_question_repository_factory(question=question)
    created = repository.create_question(question.agent_state_id, question.question, choices=question.choices)
    assert created == question
    values = cursor.execute.call_args.args[1]
    assert values[1:] == (
        question.agent_state_id,
        question.question,
        question.choices,
        question.allow_other,
        AgentQuestionStatus.PENDING.value,
    )


def test_create_validates_before_accessing_database(agent_question_repository_factory):
    repository, cursor = agent_question_repository_factory()
    with pytest.raises(ValidationError):
        repository.create_question(uuid4(), " ")
    cursor.execute.assert_not_called()


@pytest.mark.parametrize("exists", [True, False])
def test_get_question(agent_question_factory, agent_question_repository_factory, exists):
    question = agent_question_factory()
    repository, cursor = agent_question_repository_factory(question=question if exists else None)
    assert repository.get_question(question.id) == (question if exists else None)
    assert cursor.execute.call_args.args[1] == (question.id,)


def test_search_questions_queries_by_state_and_status(agent_question_factory, agent_question_repository_factory):
    main_id = uuid4()
    questions = [agent_question_factory(), agent_question_factory()]
    repository, cursor = agent_question_repository_factory(questions=questions)
    assert repository.search_questions(agent_state_id=main_id, status=AgentQuestionStatus.PENDING) == questions
    sql, values = cursor.execute.call_args.args
    assert "agent_state_id = %s" in sql
    assert "WITH RECURSIVE" not in sql
    assert values == (main_id, AgentQuestionStatus.PENDING.value)


def test_search_questions_returns_answered_questions(agent_question_factory, agent_question_repository_factory):
    question = agent_question_factory(status=AgentQuestionStatus.ANSWERED)
    repository, cursor = agent_question_repository_factory(questions=[question])
    questions = repository.search_questions(agent_state_id=question.agent_state_id, status=AgentQuestionStatus.ANSWERED)
    assert questions == [question]
    sql, values = cursor.execute.call_args.args
    assert "agent_state_id = %s" in sql
    assert "WITH RECURSIVE" not in sql
    assert values == (question.agent_state_id, AgentQuestionStatus.ANSWERED.value)


def test_update_questions_applies_a_batch_of_status_updates(agent_question_repository_factory):
    repository, cursor = agent_question_repository_factory()
    updates = [
        AgentQuestionUpdate(question_id=uuid4(), status=AgentQuestionStatus.PROCESSED),
        AgentQuestionUpdate(question_id=uuid4(), status=AgentQuestionStatus.CANCELLED),
    ]

    repository.update_questions(updates)

    sql, values = cursor.execute.call_args.args
    assert "FROM (VALUES (%s, %s, %s, %s::uuid, %s::timestamptz), (%s, %s, %s, %s::uuid, %s::timestamptz))" in sql
    assert values == (
        AgentQuestionStatus.ANSWERED.value,
        updates[0].question_id, AgentQuestionStatus.PROCESSED.value, None, None, None,
        updates[1].question_id, AgentQuestionStatus.CANCELLED.value, None, None, None,
    )


def test_cancel_pending_question(agent_question_factory, agent_question_repository_factory):
    question = agent_question_factory(status=AgentQuestionStatus.CANCELLED)
    repository, cursor = agent_question_repository_factory(question=question)
    assert repository.cancel(question.id) == question
    assert cursor.execute.call_args.args[1] == (
        AgentQuestionStatus.CANCELLED.value, question.id, AgentQuestionStatus.PENDING.value,
    )


@pytest.mark.parametrize("method,args", [("cancel", ())])
def test_closed_or_missing_question_cannot_be_changed(agent_question_repository_factory, method, args):
    repository, _ = agent_question_repository_factory()
    with pytest.raises(AgentQuestionConflict):
        getattr(repository, method)(uuid4(), *args)


@pytest.mark.parametrize("method,args", [
    ("create_question", (uuid4(), "Which format?")), ("get_question", (uuid4(),)),
    ("search_questions", (),),
    ("update_questions", ([AgentQuestionUpdate(question_id=uuid4(), status=AgentQuestionStatus.PROCESSED)],)),
    ("cancel", (uuid4(),)),
])
def test_question_database_failures_are_explicit(agent_question_repository_factory, method, args):
    repository, cursor = agent_question_repository_factory()
    cursor.execute.side_effect = RuntimeError("database unavailable")
    with pytest.raises(AgentQuestionPersistenceError) as error:
        getattr(repository, method)(*args)
    assert isinstance(error.value.__cause__, RuntimeError)


@pytest.mark.parametrize("owned", [True, False])
def test_question_repository_respects_connection_ownership(database_connection_factory, monkeypatch, owned):
    connection, _ = database_connection_factory()
    connection.__enter__.return_value = connection
    monkeypatch.setattr("agent_runtime.persistence.question_repository.get_connection", lambda: connection)
    repository = AgentQuestionRepository(None if owned else connection)
    assert repository.get_question(uuid4()) is None
    if owned:
        connection.__exit__.assert_called_once()
    else:
        connection.__enter__.assert_not_called()
        connection.close.assert_not_called()


def test_waiting_state_roundtrips_without_advancing_cursor(
    execution_state_factory, agent_state_repository_factory, agent_state_row_factory,
):
    state = execution_state_factory(message_cursor=12)
    state.execution.status = AgentLifecycleStatus.WAITING_FOR_INPUT
    state.update_progress(None, message="Waiting for your input")
    repository, _ = agent_state_repository_factory(rows=[agent_state_row_factory(state)])
    loaded = repository.load(state.execution.id, state_type=type(state), resolve_tool=GLOBAL_TOOL_REGISTRY.get, llm=object())
    assert loaded.execution.status == AgentLifecycleStatus.WAITING_FOR_INPUT
    assert loaded.progress.node is None
    assert loaded.progress.message == "Waiting for your input"
    assert loaded.execution.message_cursor == 12
