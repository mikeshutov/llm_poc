"""Question storage independent of execution snapshot saves and message cursors."""
from contextlib import nullcontext
from uuid import UUID

from psycopg import Connection
from psycopg.rows import dict_row
from pydantic import TypeAdapter

from agent_runtime.models.agent_question import AgentQuestion, AgentQuestionStatus, QuestionText
from agent_runtime.persistence.errors import AgentQuestionConflict, AgentQuestionPersistenceError
from common.config import ROLE_USER
from db.connection import get_connection


class AgentQuestionRepository:
    """Callers authorize access to the main execution before exposing its questions."""

    def __init__(self, connection: Connection | None = None):
        self._connection = connection

    def _connection_scope(self):
        return nullcontext(self._connection) if self._connection is not None else get_connection()

    def create(
        self, agent_state_id: UUID, question: str, *, choices: list[str] | None = None,
        request_id: UUID | None = None,
    ) -> AgentQuestion:
        values = {"agent_state_id": agent_state_id, "question": question, "choices": choices}
        if request_id is not None:
            values["request_id"] = request_id
        item = AgentQuestion.model_validate(values)
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """INSERT INTO agent_question (id, agent_state_id, request_id, question, choices, status)
                       VALUES (%s, %s, %s, %s, %s, %s) RETURNING *""",
                    (item.id, item.agent_state_id, item.request_id, item.question, item.choices, item.status.value),
                )
                return AgentQuestion.model_validate(cursor.fetchone())
        except Exception as exc:
            raise AgentQuestionPersistenceError("Could not create agent question") from exc

    def get(self, question_id: UUID) -> AgentQuestion | None:
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute("SELECT * FROM agent_question WHERE id = %s", (question_id,))
                row = cursor.fetchone()
                return AgentQuestion.model_validate(row) if row is not None else None
        except Exception as exc:
            raise AgentQuestionPersistenceError("Could not load agent question") from exc

    def list_pending(self, main_state_id: UUID) -> list[AgentQuestion]:
        """Read pending questions for a root and its descendants without consuming them."""
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """WITH RECURSIVE tree AS (
                         SELECT id FROM agent_state WHERE id = %s AND parent_state_id IS NULL
                         UNION ALL SELECT child.id FROM agent_state child
                         JOIN tree parent ON child.parent_state_id = parent.id
                       ) SELECT q.* FROM agent_question q JOIN tree ON q.agent_state_id = tree.id
                       WHERE q.status = %s ORDER BY q.created_at, q.id""",
                    (main_state_id, AgentQuestionStatus.PENDING.value),
                )
                return [AgentQuestion.model_validate(row) for row in cursor.fetchall()]
        except Exception as exc:
            raise AgentQuestionPersistenceError("Could not list pending agent questions") from exc

    def answer(self, question_id: UUID, answer: str, *, answer_message_id: UUID | None = None) -> AgentQuestion:
        answer = TypeAdapter(QuestionText).validate_python(answer)
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                # A linked reply must be a user message in the owning conversation.
                # Neither storing nor reading that reply acknowledges it via the cursor.
                cursor.execute(
                    """WITH RECURSIVE owners AS (
                         SELECT s.id, s.parent_state_id, s.roundtrip_id FROM agent_state s
                         JOIN agent_question q ON q.agent_state_id = s.id WHERE q.id = %s
                         UNION ALL SELECT p.id, p.parent_state_id, p.roundtrip_id FROM agent_state p
                         JOIN owners child ON child.parent_state_id = p.id
                       ) UPDATE agent_question q SET status = %s, answer = %s,
                         answer_message_id = %s, answered_at = now()
                       WHERE q.id = %s AND q.status = %s
                         AND (%s::uuid IS NULL OR EXISTS (
                           SELECT 1 FROM owners o
                           JOIN conversation_roundtrip rt ON rt.id = o.roundtrip_id
                           JOIN conversation_message m ON m.conversation_id = rt.conversation_id
                           WHERE m.id = %s AND m.role = %s
                         )) RETURNING q.*""",
                    (question_id, AgentQuestionStatus.ANSWERED.value, answer, answer_message_id,
                     question_id, AgentQuestionStatus.PENDING.value, answer_message_id, answer_message_id, ROLE_USER),
                )
                row = cursor.fetchone()
                if row is None:
                    raise AgentQuestionConflict("Question is not pending or its reply message is invalid")
                return AgentQuestion.model_validate(row)
        except AgentQuestionPersistenceError:
            raise
        except Exception as exc:
            raise AgentQuestionPersistenceError("Could not answer agent question") from exc

    def cancel(self, question_id: UUID) -> AgentQuestion:
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """UPDATE agent_question SET status = %s
                       WHERE id = %s AND status = %s RETURNING *""",
                    (AgentQuestionStatus.CANCELLED.value, question_id, AgentQuestionStatus.PENDING.value),
                )
                row = cursor.fetchone()
                if row is None:
                    raise AgentQuestionConflict("Question is not pending")
                return AgentQuestion.model_validate(row)
        except AgentQuestionPersistenceError:
            raise
        except Exception as exc:
            raise AgentQuestionPersistenceError("Could not cancel agent question") from exc
