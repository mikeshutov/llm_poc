from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from db.connection import get_connection
from llm.clients.embeddings import embed_text
from capabilities.registry.models.skill import Skill, SkillDefinition


class SkillRepository:
    def __init__(self, conn: psycopg.Connection | None = None):
        self._conn = conn or get_connection()
        register_vector(self._conn)

    @staticmethod
    def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
        return dict(row)

    def list_skills(
        self,
        *,
        query_embedding: list[float] | None = None,
        is_active: bool | None = None,
        limit: int | None = None,
        max_distance: float | None = None,
    ) -> list[Skill]:
        filters: list[str] = []
        params: list[Any] = []
        if is_active is not None:
            filters.append("is_active = %s")
            params.append(is_active)
        if query_embedding is not None:
            filters.append("skill_embedding IS NOT NULL")
            if max_distance is not None:
                filters.append("skill_embedding <=> (%s)::vector <= %s")
                params.extend([query_embedding, max(0.0, max_distance)])

        sql = """
            SELECT id, name, version, description, instructions,
                   is_active, metadata, created_at, updated_at
            FROM skills
        """
        if filters:
            sql += " WHERE " + " AND ".join(filters)
        if query_embedding is not None:
            sql += " ORDER BY skill_embedding <=> (%s)::vector ASC, name ASC, created_at ASC"
            params.append(query_embedding)
        else:
            sql += " ORDER BY name ASC, created_at ASC"
        if limit is not None:
            sql += " LIMIT %s"
            params.append(max(1, limit))

        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [Skill(**self._normalize_row(row)) for row in rows]

    def upsert(self, definition: SkillDefinition) -> Skill:
        embedding = embed_text(definition.embedding_text)
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO skills (
                    name, version, description, instructions, skill_embedding,
                    is_active, metadata
                )
                VALUES (%s, %s, %s, %s, (%s)::vector, %s, %s)
                ON CONFLICT (name) DO UPDATE SET
                    version = EXCLUDED.version,
                    description = EXCLUDED.description,
                    instructions = EXCLUDED.instructions,
                    skill_embedding = EXCLUDED.skill_embedding,
                    is_active = EXCLUDED.is_active,
                    metadata = EXCLUDED.metadata,
                    updated_at = now()
                RETURNING id, name, version, description, instructions,
                          is_active, metadata, created_at, updated_at
                """,
                (
                    definition.name,
                    definition.version,
                    definition.description,
                    definition.instructions,
                    embedding,
                    definition.is_active,
                    Jsonb(definition.metadata),
                ),
            )
            row = cur.fetchone()
        assert row is not None
        return Skill(**self._normalize_row(row))

    def delete_names(self, names: set[str]) -> int:
        if not names:
            return 0
        with self._conn.cursor() as cur:
            cur.execute("DELETE FROM skills WHERE name = ANY(%s)", (list(names),))
            return cur.rowcount

    def sync(self, definitions: Iterable[SkillDefinition]) -> list[Skill]:
        definitions = tuple(definitions)
        definition_names = {definition.name for definition in definitions}
        with self._conn.transaction():
            existing_names = {skill.name for skill in self.list_skills()}
            self.delete_names(existing_names - definition_names)
            return [self.upsert(definition) for definition in definitions]
