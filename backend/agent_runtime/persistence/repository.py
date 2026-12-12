from __future__ import annotations

from contextlib import nullcontext
from uuid import UUID
from typing import TYPE_CHECKING, Any, Callable

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from db.connection import get_connection
from agent_runtime.constants import NodeName
from agent_runtime.persistence.errors import AgentStatePersistenceError, AgentStateRevisionConflict
from agent_runtime.persistence.serialization import serialize_state, deserialize_state
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus, UNSAVED_REVISION
from agent_runtime.models.agent_execution import ExecutionState, ExecutionProgress
from capabilities.registry.repository.message_repository import MessageToolRepository
import json

if TYPE_CHECKING:
    from agent_runtime.models.agent_state import AgentState

class AgentStateRepository:
    """One execution per write. Each operation owns its connection in production."""

    def __init__(self, connection: Connection | None = None):
        self._connection = connection

    def _connection_scope(self):
        """Close connections we create, but leave injected connections to their owner."""
        return nullcontext(self._connection) if self._connection is not None else get_connection()

    def save(self, state: AgentState) -> None:
        execution = state.execution
        progress = state.progress
        try:
            snapshot = serialize_state(state)
            roundtrip_id = state.execution_context.roundtrip_id if execution.parent_state_id is None else None
            if (roundtrip_id is None) == (execution.parent_state_id is None):
                raise ValueError("An execution requires exactly one of roundtrip or parent ownership")
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                values = (str(state.agent_name), execution.status.value, execution.message_cursor,
                          progress.node.value if progress.node is not None else None,
                          progress.message, Jsonb(snapshot))
                if execution.revision == UNSAVED_REVISION:
                    cursor.execute(
                        """WITH inserted AS (
                               INSERT INTO agent_state
                               (id, roundtrip_id, parent_state_id, agent_name, status, message_cursor,
                                progress_node, progress_message, snapshot, revision)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 1)
                               RETURNING revision, roundtrip_id, status, progress_node, progress_message
                           ), logged AS (
                               INSERT INTO node_log (
                                   scope_type, scope_id, sequence, node_name, stage, event_type,
                                   level, message, payload
                               )
                               SELECT 'roundtrip', inserted.roundtrip_id,
                                      COALESCE((
                                          SELECT MAX(sequence) + 1 FROM node_log
                                          WHERE scope_type = 'roundtrip' AND scope_id = inserted.roundtrip_id
                                      ), 0),
                                      COALESCE(inserted.progress_node, 'request'), '', 'lifecycle',
                                      'info', inserted.progress_message,
                                      jsonb_build_object('status', inserted.status)
                               FROM inserted
                               WHERE inserted.roundtrip_id IS NOT NULL
                           )
                           SELECT revision FROM inserted""",
                        (execution.id, roundtrip_id, execution.parent_state_id, *values),
                    )
                else:
                    cursor.execute(
                        """WITH updated AS (
                               UPDATE agent_state SET agent_name = %s, status = %s, message_cursor = %s,
                                   progress_node = %s, progress_message = %s, snapshot = %s,
                                   revision = revision + 1, updated_at = now()
                               WHERE id = %s AND revision = %s
                                 AND parent_state_id IS NOT DISTINCT FROM %s
                                 AND roundtrip_id IS NOT DISTINCT FROM %s
                               RETURNING revision, roundtrip_id, status, progress_node, progress_message
                           ), logged AS (
                               INSERT INTO node_log (
                                   scope_type, scope_id, sequence, node_name, stage, event_type,
                                   level, message, payload
                               )
                               SELECT 'roundtrip', updated.roundtrip_id,
                                      COALESCE((
                                          SELECT MAX(sequence) + 1 FROM node_log
                                          WHERE scope_type = 'roundtrip' AND scope_id = updated.roundtrip_id
                                      ), 0),
                                      COALESCE(updated.progress_node, 'request'), '', 'lifecycle',
                                      'info', updated.progress_message,
                                      jsonb_build_object('status', updated.status)
                               FROM updated
                               WHERE updated.roundtrip_id IS NOT NULL
                           )
                           SELECT revision FROM updated""",
                        (*values, execution.id, execution.revision, execution.parent_state_id, roundtrip_id),
                    )
                row = cursor.fetchone()
                if row is None:
                    raise AgentStateRevisionConflict(f"Stale execution revision: {execution.id}")
            execution.revision = row["revision"]
        except AgentStatePersistenceError:
            raise
        except Exception as exc:
            raise AgentStatePersistenceError(f"Could not save execution {execution.id}") from exc

    def load(
        self, execution_id: UUID, *, state_type: type[AgentState], resolve_tool: Callable[..., Any],
        llm: Any | None = None, register_profiles: Callable[..., None] | None = None,
    ) -> AgentState:
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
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
                state = deserialize_state(
                    row["snapshot"], state_type, resolve_tool=resolve_tool, llm=llm, register_profiles=register_profiles,
                )
                # Temporary bridge until Temporal resumes the live AgentState directly.
                if state.execution_context.roundtrip_id is not None:
                    persisted_results = MessageToolRepository().list_tool_result_messages(
                        state.execution_context.roundtrip_id,
                    )
                    persisted_by_call_id = {
                        str(message.payload.get("provider_tool_call_id")): message
                        for message in persisted_results
                        if message.payload.get("provider_tool_call_id")
                    }
                    for index, history_message in enumerate(state.reasoner_message_history):
                        call_id = getattr(history_message, "tool_call_id", None)
                        persisted = persisted_by_call_id.get(str(call_id))
                        if persisted is None:
                            continue
                        output_payload = persisted.payload.get("output_payload")
                        if output_payload is None:
                            continue
                        state.reasoner_message_history[index] = history_message.model_copy(
                            update={"content": json.dumps(output_payload, default=str)},
                        )
                state.execution = ExecutionState(
                    id=row["id"], parent_state_id=row["parent_state_id"], revision=row["revision"],
                    message_cursor=row["message_cursor"], status=AgentLifecycleStatus(row["status"]),
                )
                state.progress = ExecutionProgress(
                    node=NodeName(row["progress_node"]) if row["progress_node"] is not None else None,
                    message=row["progress_message"],
                )
                states[state.execution.id] = state
            if execution_id not in states:
                raise AgentStatePersistenceError(f"Execution not found: {execution_id}")
            for state in states.values():
                if state.execution.parent_state_id in states:
                    states[state.execution.parent_state_id].substates[state.execution.id] = state
            return states[execution_id]
        except AgentStatePersistenceError:
            raise
        except Exception as exc:
            raise AgentStatePersistenceError(f"Could not load execution {execution_id}") from exc

    def get_main_state_id(self, roundtrip_id: UUID) -> UUID | None:
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute("SELECT id FROM agent_state WHERE roundtrip_id = %s", (roundtrip_id,))
                row = cursor.fetchone()
                return row["id"] if row else None
        except Exception as exc:
            raise AgentStatePersistenceError("Could not look up main execution") from exc

    def get_roundtrip_by_state_id(self, state_id: UUID) -> UUID | None:
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute("SELECT roundtrip_id FROM agent_state WHERE id = %s", (state_id,))
                row = cursor.fetchone()
                return row["roundtrip_id"] if row else None
        except Exception as exc:
            raise AgentStatePersistenceError("Could not look up state roundtrip") from exc

    def get_main_state_progress(self, roundtrip_id: UUID) -> dict[str, Any] | None:
        """Return the public lifecycle fields for a roundtrip's root execution."""
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """SELECT status, progress_node, progress_message, updated_at
                       FROM agent_state WHERE roundtrip_id = %s""",
                    (roundtrip_id,),
                )
                return cursor.fetchone()
        except Exception as exc:
            raise AgentStatePersistenceError("Could not load execution progress") from exc

    def load_main_state(self, roundtrip_id: UUID, **load_options) -> AgentState | None:
        execution_id = self.get_main_state_id(roundtrip_id)
        return None if execution_id is None else self.load(execution_id, **load_options)

