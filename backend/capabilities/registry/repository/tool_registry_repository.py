from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from db.connection import get_connection
from llm.clients.embeddings import embed_text
from capabilities.registry.models import RegisteredTool

class ToolRegistryRepository:
    def __init__(self, conn: psycopg.Connection | None = None):
        self._conn = conn or get_connection()
        register_vector(self._conn)

    @staticmethod
    def _normalize_row(row: dict) -> dict:
        normalized = dict(row)
        for field_name in ("created_at", "updated_at"):
            value = normalized.get(field_name)
            if value is not None and hasattr(value, "isoformat"):
                normalized[field_name] = value
        return normalized

    def list_tools(
        self,
        *,
        query_embedding: list[float] | None = None,
        is_active: bool | None = None,
        limit: int | None = None,
    ) -> list[RegisteredTool]:
        filters: list[str] = []
        params: list[object] = []
        if is_active is not None:
            filters.append("is_active = %s")
            params.append(is_active)
        if query_embedding is not None:
            filters.append("tool_embedding IS NOT NULL")

        sql = """
            SELECT id, name, version, description, result_type,
                   rate_limit_key, retry_policy, rate_limit_policy,
                   is_active, metadata, created_at, updated_at
            FROM tools
        """
        if filters:
            sql += " WHERE " + " AND ".join(filters)
        if query_embedding is not None:
            sql += " ORDER BY tool_embedding <=> (%s)::vector ASC, name ASC, created_at ASC"
            params.append(query_embedding)
        else:
            sql += " ORDER BY name ASC, created_at ASC"
        if limit is not None:
            sql += " LIMIT %s"
            params.append(max(1, limit))

        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [RegisteredTool(**self._normalize_row(row)) for row in rows]

    def upsert(self, definition: RegisteredTool) -> RegisteredTool:
        embedding_source = definition.embedding_text or f"{definition.name}\n{definition.description}"
        tool_embedding = embed_text(embedding_source) if embedding_source else None
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO tools (
                    name, version, description, tool_embedding, result_type, rate_limit_key,
                    retry_policy, rate_limit_policy, is_active, metadata
                )
                VALUES (%s, %s, %s, (%s)::vector, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (name)
                DO UPDATE SET
                    version = EXCLUDED.version,
                    description = EXCLUDED.description,
                    tool_embedding = EXCLUDED.tool_embedding,
                    result_type = EXCLUDED.result_type,
                    rate_limit_key = EXCLUDED.rate_limit_key,
                    retry_policy = EXCLUDED.retry_policy,
                    rate_limit_policy = EXCLUDED.rate_limit_policy,
                    is_active = EXCLUDED.is_active,
                    metadata = EXCLUDED.metadata,
                    updated_at = now()
                RETURNING id, name, version, description, result_type,
                          rate_limit_key, retry_policy, rate_limit_policy,
                          is_active, metadata, created_at, updated_at
                """,
                (
                    definition.name,
                    definition.version,
                    definition.description,
                    tool_embedding,
                    definition.result_type,
                    definition.rate_limit_key,
                    Jsonb(asdict(definition.retry_policy)),
                    None if definition.rate_limit_policy is None else Jsonb(asdict(definition.rate_limit_policy)),
                    definition.is_active,
                    Jsonb(definition.metadata),
                ),
            )
            row = cur.fetchone()
        assert row is not None
        return RegisteredTool(**self._normalize_row(row))

    def delete_names(self, names: set[str]) -> int:
        if not names:
            return 0
        with self._conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM tools
                WHERE name = ANY(%s)
                """,
                (list(names),),
            )
            return cur.rowcount

    def sync(self, definitions: Iterable[RegisteredTool]) -> list[RegisteredTool]:
        definitions = tuple(definitions)
        definition_names = {definition.name for definition in definitions}

        with self._conn.transaction():
            existing_names = {definition.name for definition in self.list_tools()}
            self.delete_names(existing_names - definition_names)
            return [self.upsert(definition) for definition in definitions]
