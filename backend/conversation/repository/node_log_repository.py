from __future__ import annotations

from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from agent_runtime.constants import NodeName
from common.data import bounded_json_value
from conversation.models.logs import NodeLog


class NodeLogRepository:
    """Persist and query diagnostic logs scoped to a conversation entity."""

    def __init__(self, conn: psycopg.Connection):
        self._conn = conn

    def append(
        self,
        scope_type: str,
        scope_id: UUID,
        *,
        node_name: NodeName | str,
        stage: str = "",
        event_type: str,
        level: str = "info",
        message: str = "",
        payload: dict[str, Any] | None = None,
        duration_ms: int | None = None,
        correlation_id: UUID | None = None,
    ) -> NodeLog:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"{scope_type}:{scope_id}",),
            )
            cur.execute(
                """
                INSERT INTO node_log (
                    scope_type, scope_id, sequence, node_name, stage, event_type, level,
                    message, payload, duration_ms, correlation_id
                )
                SELECT %s, %s, COALESCE(MAX(sequence), -1) + 1, %s, %s, %s, %s,
                       %s, %s, %s, %s
                FROM node_log
                WHERE scope_type = %s AND scope_id = %s
                RETURNING id, scope_type, scope_id, sequence, node_name, stage, event_type,
                          level, message, payload, duration_ms, correlation_id, created_at
                """,
                (
                    scope_type,
                    scope_id,
                    node_name.value if hasattr(node_name, "value") else str(node_name),
                    stage,
                    event_type,
                    level,
                    message[:2_000],
                    Jsonb(bounded_json_value(payload or {}, max_bytes=64_000)),
                    duration_ms,
                    correlation_id,
                    scope_type,
                    scope_id,
                ),
            )
            row = cur.fetchone()
            assert row is not None
            return NodeLog(**row)

    def list(
        self,
        scope_type: str,
        scope_id: UUID,
        *,
        node_name: NodeName | str | None = None,
        stage: str | None = None,
        event_type: str | None = None,
        level: str | None = None,
        after_sequence: int | None = None,
    ) -> list[NodeLog]:
        filters = ["scope_type = %s", "scope_id = %s"]
        if node_name is not None and hasattr(node_name, "value"):
            node_name = node_name.value
        params: list[Any] = [scope_type, scope_id]
        if after_sequence is not None:
            filters.append("sequence > %s")
            params.append(after_sequence)
        for column, value in (("node_name", node_name), ("stage", stage), ("event_type", event_type), ("level", level)):
            if value:
                filters.append(f"{column} = %s")
                params.append(value)
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"""
                SELECT id, scope_type, scope_id, sequence, node_name, stage, event_type,
                       level, message, payload, duration_ms, correlation_id, created_at
                FROM node_log
                WHERE {' AND '.join(filters)}
                ORDER BY sequence ASC
                """,
                params,
            )
            return [NodeLog(**row) for row in cur.fetchall()]
