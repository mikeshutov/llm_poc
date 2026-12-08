"""Question storage independent of execution snapshot saves and message cursors."""
from contextlib import nullcontext
from uuid import UUID

from psycopg import Connection
from psycopg.rows import dict_row
from agent_runtime.models.agent_question import AgentQuestion, AgentQuestionStatus, AgentQuestionUpdate, QuestionText
from agent_runtime.persistence.errors import AgentQuestionConflict, AgentQuestionPersistenceError
from db.connection import get_connection


class AgentQuestionRepository:
    """Callers authorize access to the main execution before exposing its questions."""

    def __init__(self, connection: Connection | None = None):
        self._connection = connection

    def _connection_scope(self):
        return nullcontext(self._connection) if self._connection is not None else get_connection()

    def create_question(
        self, agent_state_id: UUID, question: str, *, choices: list[str] | None = None,
    ) -> AgentQuestion:
        item = AgentQuestion.model_validate({"agent_state_id": agent_state_id, "question": question, "choices": choices})
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """INSERT INTO agent_question (id, agent_state_id, question, choices, status)
                       VALUES (%s, %s, %s, %s, %s) RETURNING *""",
                    (item.id, item.agent_state_id, item.question, item.choices, item.status.value),
                )
                return AgentQuestion.model_validate(cursor.fetchone())
        except Exception as exc:
            raise AgentQuestionPersistenceError("Could not create agent question") from exc

    def get_question(self, question_id: UUID) -> AgentQuestion | None:
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute("SELECT * FROM agent_question WHERE id = %s", (question_id,))
                row = cursor.fetchone()
                return AgentQuestion.model_validate(row) if row is not None else None
        except Exception as exc:
            raise AgentQuestionPersistenceError("Could not load agent question") from exc

<<<<<<< HEAD
    def search_questions(
        self,
        *,
        agent_state_id: UUID | None = None,
        question_id: UUID | None = None,
        status: AgentQuestionStatus | None = None,
    ) -> list[AgentQuestion]:
        """Search questions using any combination of ownership and lifecycle filters."""
=======
    def get_owner_roundtrip_id(self, question_id: UUID) -> UUID | None:
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """WITH RECURSIVE owners AS (
                         SELECT s.id, s.parent_state_id, s.roundtrip_id
                         FROM agent_state s
                         JOIN agent_question q ON q.agent_state_id = s.id
                         WHERE q.id = %s
                         UNION ALL
                         SELECT parent.id, parent.parent_state_id, parent.roundtrip_id
                         FROM agent_state parent
                         JOIN owners child ON child.parent_state_id = parent.id
                       )
                       SELECT roundtrip_id FROM owners WHERE roundtrip_id IS NOT NULL LIMIT 1""",
                    (question_id,),
                )
                row = cursor.fetchone()
                return row["roundtrip_id"] if row else None
        except Exception as exc:
            raise AgentQuestionPersistenceError("Could not resolve question owner") from exc

    def list_pending(self, main_state_id: UUID) -> list[AgentQuestion]:
        """Read pending questions for a root and its descendants without consuming them."""
>>>>>>> 19d69d23 (questions endpoints and tooling)
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                filters: list[str] = []
                parameters: list[object] = []
                if agent_state_id is not None:
                    filters.append("agent_state_id = %s")
                    parameters.append(agent_state_id)
                if question_id is not None:
                    filters.append("id = %s")
                    parameters.append(question_id)
                if status is not None:
                    filters.append("status = %s")
                    parameters.append(status.value)
                where_clause = f" WHERE {' AND '.join(filters)}" if filters else ""
                cursor.execute(
                    f"""SELECT * FROM agent_question
                       {where_clause}
                       ORDER BY q.created_at, q.id""",
                    tuple(parameters),
                )
                return [AgentQuestion.model_validate(row) for row in cursor.fetchall()]
        except Exception as exc:
            raise AgentQuestionPersistenceError("Could not search agent questions") from exc

    def update_questions(self, updates: list[AgentQuestionUpdate]) -> list[AgentQuestion]:
        if not updates:
            return []
        try:
            values = ", ".join(["(%s, %s, %s, %s, %s)"] * len(updates))
            parameters = tuple(
                value
                for update in updates
                for value in (
                    update.question_id,
                    update.status.value if update.status is not None else None,
                    update.answer,
                    update.answer_message_id,
                    update.answered_at,
                )
            )
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    f"""UPDATE agent_question SET
                           status = COALESCE(updates.status, agent_question.status),
                           answer = COALESCE(updates.answer, agent_question.answer),
                           answer_message_id = COALESCE(
                               updates.answer_message_id, agent_question.answer_message_id
                           ),
                           answered_at = COALESCE(
                               updates.answered_at,
                               CASE WHEN updates.status = %s THEN now() ELSE agent_question.answered_at END
                           )
                       FROM (VALUES {values}) AS updates(
                           id, status, answer, answer_message_id, answered_at
                       )
                       WHERE agent_question.id = updates.id
                       RETURNING agent_question.*""",
                    (*parameters, AgentQuestionStatus.ANSWERED.value),
                )
                return [AgentQuestion.model_validate(row) for row in cursor.fetchall()]
        except Exception as exc:
            raise AgentQuestionPersistenceError("Could not update agent questions") from exc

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
