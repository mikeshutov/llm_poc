import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.rows import dict_row

from agent_runtime.persistence.repository import AgentStateRepository
from agent_runtime.persistence.snapshot import ExecutionSnapshot
from common.config import ROLE_TOOL, ROLE_USER
from conversation.models.conversation_models import ConversationMessageKind, ConversationMessageVisibility


@pytest.fixture
def agent_state_row_factory():
    def create(state, **overrides):
        return {
            "id": state.execution_id,
            "parent_state_id": state.parent_state_id,
            "roundtrip_id": state.execution_context.roundtrip_id if state.parent_state_id is None else None,
            "snapshot": ExecutionSnapshot.capture(state),
            "status": state.status,
            "revision": state.revision,
            "message_cursor": state.message_cursor,
            "progress_phase": state.progress_phase,
            "progress_message": state.progress_message,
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
            migration = Path(__file__).parents[2] / "db/migrations/035_agent_execution_state.sql"
            connection.execute(migration.read_text())

            @contextmanager
            def connect():
                with psycopg.connect(url, autocommit=True, row_factory=dict_row) as other:
                    other.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
                    yield other

            yield connection, connect, conversation_id, turns
        finally:
            # Only the schema created by this fixture can be removed.
            connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
