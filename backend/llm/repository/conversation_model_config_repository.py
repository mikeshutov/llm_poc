from __future__ import annotations

from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from db.connection import get_connection
from llm.conversation_model_config import ConversationModelConfig, DEFAULT_MODEL, DEFAULT_MODEL_PROVIDER


class ConversationModelConfigRepository:
    """Resolves the system -> user -> conversation model hierarchy."""

    def __init__(self, conn: psycopg.Connection | None = None):
        self._conn = conn or get_connection()

    def resolve(self, conversation_id: UUID) -> ConversationModelConfig:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT cmd.provider AS conversation_provider,
                       cmd.model AS conversation_model,
                       up.default_model_provider AS user_provider,
                       up.default_model AS user_model
                FROM conversation c
                LEFT JOIN conversation_model_default cmd ON cmd.conversation_id = c.id
                LEFT JOIN user_profile up ON up.user_id = c.user_id
                WHERE c.id = %s
                """,
                (conversation_id,),
            )
            row = cur.fetchone()
        if row is None:
            raise ValueError(f"Conversation not found: {conversation_id}")
        return ConversationModelConfig(
            provider=row.get("conversation_provider") or row.get("user_provider") or DEFAULT_MODEL_PROVIDER,
            model=row.get("conversation_model") or row.get("user_model") or DEFAULT_MODEL,
        )

    def get_override(self, conversation_id: UUID) -> ConversationModelConfig | None:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                "SELECT provider, model FROM conversation_model_default WHERE conversation_id = %s",
                (conversation_id,),
            )
            row = cur.fetchone()
        return ConversationModelConfig(**row) if row else None

    def set_override(self, conversation_id: UUID, provider: str, model: str) -> ConversationModelConfig:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO conversation_model_default (conversation_id, provider, model)
                VALUES (%s, %s, %s)
                ON CONFLICT (conversation_id)
                DO UPDATE SET provider = EXCLUDED.provider, model = EXCLUDED.model, updated_at = now()
                RETURNING provider, model
                """,
                (conversation_id, provider, model),
            )
            row = cur.fetchone()
            assert row is not None
        return ConversationModelConfig(**row)

    def clear_override(self, conversation_id: UUID) -> None:
        with self._conn.cursor() as cur:
            cur.execute("DELETE FROM conversation_model_default WHERE conversation_id = %s", (conversation_id,))
