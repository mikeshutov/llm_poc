import os
from datetime import datetime, timezone
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.rows import dict_row

from agent_runtime.persistence.repository import AgentStateRepository
from agent_runtime.persistence.errors import AgentStateRevisionConflict
from agent_runtime.persistence.serialization import serialize_state, deserialize_state
from agent_runtime.models.agent_state import AgentState
from agent_runtime.models.agent_question import AgentQuestion, AgentQuestionStatus
from agent_runtime.persistence.question_repository import AgentQuestionRepository
from agent_runtime.models.agent_lifecycle import UNSAVED_REVISION
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, register_agent_tools
from common.config import ROLE_TOOL, ROLE_USER
from conversation.models.conversation_models import ConversationMessageKind, ConversationMessageVisibility


@pytest.fixture
def execution_state_factory(agent_state_factory, execution_context_factory):
    """Build a real execution, optionally attaching it to an immediate parent."""
    def create(*, parent=None, revision=UNSAVED_REVISION, message_cursor=None, **kwargs):
        if "execution_context" not in kwargs:
            kwargs["execution_context"] = (
                deepcopy(parent.execution_context) if parent is not None else execution_context_factory(
                    conversation_id=str(uuid4()), roundtrip_id=uuid4(),
                )
            )
        state = agent_state_factory(**kwargs)
        state.execution.revision = revision
        if parent is not None:
            state.execution.parent_state_id = parent.execution.id
            state.execution.message_cursor = parent.execution.message_cursor
            parent.substates[state.execution.id] = state
        if message_cursor is not None:
            state.execution.message_cursor = message_cursor
        return state
    return create


@pytest.fixture
def record_agent_saves(monkeypatch, agent_state_row_factory):
    """Record detached snapshots and enforce revisions without touching a database."""
    def create(*, error=None):
        records = []
        revisions = {}
        lock = Lock()

        def save(state):
            with lock:
                if error is not None:
                    raise error
                expected = revisions.get(state.execution.id, state.execution.revision)
                if state.execution.revision != expected:
                    raise AgentStateRevisionConflict("Stale test execution revision")
                record = agent_state_row_factory(state, revision=state.execution.revision + 1)
                state.execution.revision = record["revision"]
                revisions[state.execution.id] = state.execution.revision
                records.append(record)

        monkeypatch.setattr(AgentState, "save_state", save)
        return records
    return create


@pytest.fixture
def restore_agent_state():
    def restore(snapshot, *, resolve_tool=GLOBAL_TOOL_REGISTRY.get):
        return deserialize_state(
            snapshot, AgentState, resolve_tool=resolve_tool, llm=object(), register_profiles=register_agent_tools,
        )
    return restore


@pytest.fixture
def agent_state_row_factory():
    def create(state, **overrides):
        return {
            "id": state.execution.id,
            "parent_state_id": state.execution.parent_state_id,
            "roundtrip_id": state.execution_context.roundtrip_id if state.execution.parent_state_id is None else None,
            "snapshot": serialize_state(state),
            "status": state.execution.status,
            "revision": state.execution.revision,
            "message_cursor": state.execution.message_cursor,
            "progress_node": state.progress.node,
            "progress_message": state.progress.message,
            **overrides,
        }
    return create


@pytest.fixture
def agent_state_repository_factory(database_connection_factory):
    def create(**kwargs):
        connection, cursor = database_connection_factory(**kwargs)
        return AgentStateRepository(connection), cursor
    return create


@pytest.fixture
def agent_question_factory():
    def create(*, status=AgentQuestionStatus.PENDING, **overrides):
        values = {
            "agent_state_id": uuid4(), "question": "Which approach should I use?",
            "created_at": datetime.now(timezone.utc), "status": status,
        }
        if status in {AgentQuestionStatus.ANSWERED, AgentQuestionStatus.PROCESSED}:
            values.update(answer="Use the recommended approach.", answered_at=datetime.now(timezone.utc))
        return AgentQuestion.model_validate({**values, **overrides})
    return create


@pytest.fixture
def agent_question_repository_factory(database_connection_factory):
    def create(*, question=None, questions=()):
        connection, cursor = database_connection_factory(
            row=question.model_dump() if question is not None else None,
            rows=[item.model_dump() for item in questions],
        )
        return AgentQuestionRepository(connection), cursor
    return create


@pytest.fixture
def persisted_execution_tree(execution_test_database, execution_state_factory, execution_context_factory):
    connection, _, conversation_id, turns = execution_test_database
    repository = AgentStateRepository(connection)
    root = execution_state_factory(execution_context=execution_context_factory(
        conversation_id=str(conversation_id), roundtrip_id=turns[0],
    ))
    child = execution_state_factory(parent=root)
    grandchild = execution_state_factory(parent=child)
    for state in (root, child, grandchild):
        repository.save(state)
    return root, child, grandchild


@pytest.fixture
def execution_test_database():
    """Opt-in PostgreSQL integration tests, isolated from application tables."""
    url = os.getenv("AGENT_STATE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set AGENT_STATE_TEST_DATABASE_URL to an explicit test database")
    schema = "agent_state_test_" + uuid4().hex
    with psycopg.connect(url, autocommit=True, row_factory=dict_row) as connection:
        if not connection.execute("SELECT 1 FROM pg_type WHERE typname = 'vector'").fetchone():
            pytest.skip("Test database needs the pgvector extension")
        connection.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            connection.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
            connection.execute("""
                CREATE TABLE conversation (id UUID PRIMARY KEY);
                CREATE TABLE conversation_roundtrip (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    conversation_id UUID NOT NULL REFERENCES conversation(id) ON DELETE CASCADE,
                    message_index INT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
                    roundtrip_summary TEXT, roundtrip_summary_embedding vector,
                    created_at TIMESTAMPTZ DEFAULT now(), updated_at TIMESTAMPTZ DEFAULT now(),
                    metadata JSONB NOT NULL DEFAULT '{}', UNIQUE(conversation_id, message_index)
                );
                CREATE TABLE conversation_message (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    roundtrip_id UUID NOT NULL REFERENCES conversation_roundtrip(id) ON DELETE CASCADE,
                    sequence INT NOT NULL, kind TEXT NOT NULL, visibility TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL DEFAULT '',
                    payload JSONB NOT NULL DEFAULT '{}', metadata JSONB NOT NULL DEFAULT '{}',
                    parent_message_id UUID, is_subagent BOOLEAN NOT NULL DEFAULT false,
                    subagent_name TEXT, visible_evidence_ids TEXT[],
                    created_at TIMESTAMPTZ DEFAULT now(), embedding vector,
                    UNIQUE(roundtrip_id, sequence)
                );
            """)
            conversation_id = uuid4()
            turns = [uuid4(), uuid4()]
            connection.execute("INSERT INTO conversation VALUES (%s)", (conversation_id,))
            for index, turn in enumerate(turns):
                connection.execute("INSERT INTO conversation_roundtrip(id, conversation_id, message_index) VALUES (%s, %s, %s)",
                                   (turn, conversation_id, index))
            for turn, sequence, role, content in [(turns[1], 0, ROLE_USER, "second"),
                                                   (turns[0], 2, ROLE_TOOL, "result"),
                                                   (turns[0], 0, ROLE_USER, "first")]:
                kind = ConversationMessageKind.USER if role == ROLE_USER else ConversationMessageKind.TOOL_RESULT
                connection.execute("""INSERT INTO conversation_message(roundtrip_id, sequence, kind, visibility, role, content)
                                      VALUES (%s, %s, %s, %s, %s, %s)""",
                                   (turn, sequence, kind.value, ConversationMessageVisibility.VISIBLE.value, role, content))
            migrations = Path(__file__).parents[2] / "db/migrations"
            for name in ("035_agent_execution_state.sql", "036_agent_questions.sql", "038_waiting_for_input_roundtrip.sql"):
                connection.execute((migrations / name).read_text())

            @contextmanager
            def connect():
                with psycopg.connect(url, autocommit=True, row_factory=dict_row) as other:
                    other.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
                    yield other

            yield connection, connect, conversation_id, turns
        finally:
            # Only the schema created by this fixture can be removed.
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
