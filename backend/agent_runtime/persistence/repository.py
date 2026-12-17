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
from conversation.repository.node_log_repository import NodeLogRepository
from common.logging import LogEventType
import json

if TYPE_CHECKING:
    from agent_runtime.models.agent_state import AgentState

class AgentStateRepository:
    """One execution per write. Each operation owns its connection in production."""

    def __init__(self, connection: Connection | None = None):
        self._connection = connection
        self._node_log_repository = NodeLogRepository(connection) if connection is not None else None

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
            with self._connection_scope() as connection:
                node_log_repository = self._node_log_repository or NodeLogRepository(connection)
                values = (str(state.agent_name), execution.status.value, execution.message_cursor,
                          progress.node.value if progress.node is not None else None,
                          progress.message, Jsonb(snapshot))
                with connection.transaction():
                    with connection.cursor(row_factory=dict_row) as cursor:
                        if execution.revision == UNSAVED_REVISION:
                            cursor.execute(
                                """INSERT INTO agent_state
                                   (id, roundtrip_id, parent_state_id, agent_name, status, message_cursor,
                                    progress_node, progress_message, snapshot, revision)
                                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 1)
                                   RETURNING revision""",
                                (execution.id, roundtrip_id, execution.parent_state_id, *values),
                            )
                        else:
                            cursor.execute(
                                """UPDATE agent_state SET agent_name = %s, status = %s, message_cursor = %s,
                                       progress_node = %s, progress_message = %s, snapshot = %s,
                                       revision = revision + 1, updated_at = now()
                                   WHERE id = %s AND revision = %s
                                     AND parent_state_id IS NOT DISTINCT FROM %s
                                     AND roundtrip_id IS NOT DISTINCT FROM %s
                                   RETURNING revision""",
                                (*values, execution.id, execution.revision, execution.parent_state_id, roundtrip_id),
                            )
                        row = cursor.fetchone()
                    if row is None:
                        raise AgentStateRevisionConflict(f"Stale execution revision: {execution.id}")
                    if roundtrip_id is not None:
                        node_log_repository.append(
                            "roundtrip",
                            UUID(str(roundtrip_id)),
                            node_name=progress.node.value if progress.node is not None else "request",
                            event_type=LogEventType.LIFECYCLE,
                            message=progress.message,
                            payload={"status": execution.status.value},
                        )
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
                    persisted_results = MessageToolRepository().list_tool_messages(
                        type=MessageToolRepository.ListType.RESULT_MESSAGES,
                        roundtrip_id=state.execution_context.roundtrip_id,
                    )
                    persisted_by_call_id = {
                        str(message.payload.get("provider_tool_call_id")): message
                        for message in persisted_results
                        if message.payload.get("provider_tool_call_id")
                    }
                    for index, history_message in enumerate(state.reasoner_message_history):
                        call_id = getattr(history_message, "tool_call_id", None)
                        if call_id is not None and str(call_id) in state.released_tool_call_ids:
                            continue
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

    def get_state(
        self,
        *,
        state_id: UUID | None = None,
        roundtrip_id: UUID | None = None,
    ) -> dict[str, Any] | None:
        """Return one persisted state row by state ID or root roundtrip ID."""
        if (state_id is None) == (roundtrip_id is None):
            raise ValueError("Specify exactly one of state_id or roundtrip_id")
        try:
            with self._connection_scope() as connection, connection.cursor(row_factory=dict_row) as cursor:
                cursor.execute(
                    """SELECT id, roundtrip_id, parent_state_id, agent_name, status,
                              message_cursor, progress_node, progress_message,
                              snapshot, revision, updated_at
                       FROM agent_state
                       WHERE id = %s OR roundtrip_id = %s""",
                    (state_id, roundtrip_id),
                )
                return cursor.fetchone()
        except Exception as exc:
            raise AgentStatePersistenceError("Could not look up agent state") from exc

    def load_main_state(self, roundtrip_id: UUID, **load_options) -> AgentState | None:
        state = self.get_state(roundtrip_id=roundtrip_id)
        return None if state is None else self.load(state["id"], **load_options)

