from __future__ import annotations

from uuid import UUID
from typing import TYPE_CHECKING, Any, Callable

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from db.connection import get_connection
from agent_runtime.persistence.errors import AgentStatePersistenceError, AgentStateRevisionConflict
from agent_runtime.persistence.snapshot import ExecutionSnapshot
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus, ProgressPhase, UNSAVED_REVISION

if TYPE_CHECKING:
    from agent_runtime.models.agent_state import AgentState


class AgentStateRepository:
    """One execution per write. Each operation owns its connection in production."""

    def __init__(self, connection: Connection | None = None):
        self._connection = connection

    def save(self, state: AgentState) -> None:
        connection = None
        try:
            snapshot = ExecutionSnapshot.capture(state)
            roundtrip_id = state.execution_context.roundtrip_id if state.parent_state_id is None else None
            if (roundtrip_id is None) == (state.parent_state_id is None):
                raise ValueError("An execution requires exactly one of roundtrip or parent ownership")
            connection = self._connection or get_connection()
            with connection.cursor(row_factory=dict_row) as cursor:
                values = (str(state.agent_name), state.status.value, state.message_cursor, state.progress_phase.value,
                          state.progress_message, Jsonb(snapshot))
                if state.revision == UNSAVED_REVISION:
                    cursor.execute(
                        """INSERT INTO agent_state
                           (id, roundtrip_id, parent_state_id, agent_name, status, message_cursor,
                            progress_phase, progress_message, snapshot, revision)
                           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 1)
                           RETURNING revision""",
                        (state.execution_id, roundtrip_id, state.parent_state_id, *values),
                    )
                else:
                    cursor.execute(
                        """UPDATE agent_state SET agent_name = %s, status = %s, message_cursor = %s,
                           progress_phase = %s, progress_message = %s, snapshot = %s,
                           revision = revision + 1, updated_at = now()
                           WHERE id = %s AND revision = %s
                             AND parent_state_id IS NOT DISTINCT FROM %s
                             AND roundtrip_id IS NOT DISTINCT FROM %s
                           RETURNING revision""",
                        (*values, state.execution_id, state.revision, state.parent_state_id, roundtrip_id),
                    )
                row = cursor.fetchone()
                if row is None:
                    raise AgentStateRevisionConflict(f"Stale execution revision: {state.execution_id}")
                state.revision = row["revision"]
        except AgentStatePersistenceError:
            raise
        except Exception as exc:
            raise AgentStatePersistenceError(f"Could not save execution {state.execution_id}") from exc
        finally:
            if connection is not None and self._connection is None:
                connection.close()

    def load(
        self, execution_id: UUID, *, state_type: type[AgentState], resolve_tool: Callable[..., Any],
        llm: Any | None = None, register_profiles: Callable[..., None] | None = None,
    ) -> AgentState:
        connection = None
        try:
            connection = self._connection or get_connection()
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """WITH RECURSIVE tree AS (
                         SELECT * FROM agent_state WHERE id = %s
                         UNION ALL SELECT child.* FROM agent_state child
                         JOIN tree parent ON child.parent_state_id = parent.id
                       ) SELECT * FROM tree""", (execution_id,),
                )
                rows = cursor.fetchall()
            states: dict[UUID, AgentState] = {}
            for row in rows:
                state = ExecutionSnapshot.model_validate(row["snapshot"]).restore(
                    state_type, resolve_tool=resolve_tool, llm=llm, register_profiles=register_profiles,
                )
                for attribute, column in (("execution_id", "id"), ("parent_state_id", "parent_state_id"),
                                          ("revision", "revision"),
                                          ("message_cursor", "message_cursor"),
                                          ("progress_message", "progress_message")):
                    setattr(state, attribute, row[column])
                state.status = AgentLifecycleStatus(row["status"])
                state.progress_phase = ProgressPhase(row["progress_phase"])
                states[state.execution_id] = state
            if execution_id not in states:
                raise AgentStatePersistenceError(f"Execution not found: {execution_id}")
            for state in states.values():
                if state.parent_state_id in states:
                    states[state.parent_state_id].substates[state.execution_id] = state
            return states[execution_id]
        except AgentStatePersistenceError:
            raise
        except Exception as exc:
            raise AgentStatePersistenceError(f"Could not load execution {execution_id}") from exc
        finally:
            if connection is not None and self._connection is None:
                connection.close()

    def get_main_state_id(self, roundtrip_id: UUID) -> UUID | None:
        connection = None
        try:
            connection = self._connection or get_connection()
            with connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute("SELECT id FROM agent_state WHERE roundtrip_id = %s", (roundtrip_id,))
                row = cursor.fetchone()
                return row["id"] if row else None
        except Exception as exc:
            raise AgentStatePersistenceError("Could not look up main execution") from exc
        finally:
            if connection is not None and self._connection is None:
                connection.close()

    def load_main_state(self, roundtrip_id: UUID, **load_options) -> AgentState | None:
        execution_id = self.get_main_state_id(roundtrip_id)
        return None if execution_id is None else self.load(execution_id, **load_options)
