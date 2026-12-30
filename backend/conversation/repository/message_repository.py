from __future__ import annotations

from typing import Any, Sequence
from uuid import UUID

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from agent_runtime.tool_payload import serialize_tool_payload
from common.config import ROLE_USER
from common.data import bounded_json_value
from conversation.models.messages import (
    ConversationMessage,
    ConversationMessageKind,
    ConversationMessageVisibility,
)
from db.connection import get_connection


class MessageRepository:
    def __init__(self, conn: psycopg.Connection | None = None):
        self._conn = conn or get_connection()
        register_vector(self._conn)

    @property
    def connection(self) -> psycopg.Connection:
        return self._conn

    def create_message(
        self,
        roundtrip_id: UUID,
        *,
        kind: ConversationMessageKind | str,
        role: str,
        content: str = "",
        visibility: ConversationMessageVisibility | str = ConversationMessageVisibility.VISIBLE,
        payload: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        parent_message_id: UUID | None = None,
        is_subagent: bool = False,
        subagent_name: str | None = None,
        visible_evidence_ids: list[str] | None = None,
    ) -> ConversationMessage:
        message_embedding = None
        embedding_text = (content or "").strip()
        if embedding_text and visibility == ConversationMessageVisibility.VISIBLE and kind in {
            ConversationMessageKind.USER,
            ConversationMessageKind.ASSISTANT,
            ConversationMessageKind.SYNTHESIS,
        }:
            try:
                from llm.clients.embeddings import embed_text
                message_embedding = embed_text(embedding_text)
            except Exception:
                message_embedding = None
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                WITH conversation_index AS (
                    UPDATE conversation
                    SET next_message_index = next_message_index + 1,
                        updated_at = now()
                    WHERE id = (SELECT conversation_id FROM conversation_roundtrip WHERE id = %s)
                    RETURNING id, next_message_index - 1 AS message_index
                ), local_index AS (
                    UPDATE conversation_roundtrip rt
                    SET next_message_sequence = next_message_sequence + 1
                    FROM conversation_index ci WHERE rt.id = %s AND rt.conversation_id = ci.id
                    RETURNING rt.id, rt.conversation_id, rt.next_message_sequence - 1 AS sequence,
                              ci.message_index
                )
                INSERT INTO conversation_message (
                    roundtrip_id, conversation_id, message_index, sequence, kind, visibility, role, content,
                    payload, metadata, parent_message_id, is_subagent, subagent_name, visible_evidence_ids, embedding
                )
                SELECT id, conversation_id, message_index, sequence, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, (%s)::vector
                FROM local_index
                RETURNING id, roundtrip_id, conversation_id, message_index, sequence, kind, visibility, role,
                          content, payload, metadata, parent_message_id, is_subagent,
                          subagent_name, visible_evidence_ids, created_at, embedding
                """,
                (
                    roundtrip_id,
                    roundtrip_id,
                    kind.value if isinstance(kind, ConversationMessageKind) else str(kind),
                    visibility.value if isinstance(visibility, ConversationMessageVisibility) else str(visibility),
                    role,
                    content or "",
                    Jsonb(serialize_tool_payload(payload or {}, max_bytes=256_000)),
                    Jsonb(bounded_json_value(metadata or {}, max_bytes=16_000)),
                    parent_message_id,
                    is_subagent,
                    subagent_name,
                    visible_evidence_ids,
                    message_embedding,
                ),
            )
            row = cur.fetchone()
            assert row is not None
            return ConversationMessage(**row)

    def list_messages(
        self,
        roundtrip_id: UUID | None = None,
        *,
        conversation_ids: Sequence[UUID] | None = None,
        include_internal: bool = True,
        exclude_subagents: bool = False,
        after_message_index: int | None = None,
        role: str | None = None,
    ) -> list[ConversationMessage]:
        if (roundtrip_id is None) == (conversation_ids is None):
            raise ValueError("Specify exactly one of roundtrip_id or conversation_ids")
        if conversation_ids is not None and not conversation_ids:
            return []
        with self._conn.cursor(row_factory=dict_row) as cur:
            query = """
                SELECT cm.id, cm.roundtrip_id, cm.conversation_id, cm.message_index, cm.sequence,
                       cm.kind, cm.visibility, cm.role, cm.content, cm.payload, cm.metadata,
                       cm.parent_message_id, cm.is_subagent, cm.subagent_name,
                       cm.visible_evidence_ids, cm.created_at, cm.embedding
                FROM conversation_message cm
            """
            params: list[Any] = []
            if roundtrip_id is not None:
                query += " WHERE cm.roundtrip_id = %s"
                params.append(roundtrip_id)
            else:
                query += " JOIN conversation_roundtrip rt ON rt.id = cm.roundtrip_id WHERE rt.conversation_id = ANY(%s)"
                params.append(list(conversation_ids))
            if after_message_index is not None:
                query += " AND cm.message_index > %s"
                params.append(after_message_index)
            if not include_internal:
                query += " AND cm.visibility = %s"
                params.append(ConversationMessageVisibility.VISIBLE.value)
            if exclude_subagents:
                query += " AND NOT cm.is_subagent"
            if role is not None:
                query += " AND cm.role = %s"
                params.append(role)
            query += " ORDER BY cm.message_index ASC, cm.sequence ASC"
            cur.execute(query, params)
            return [ConversationMessage(**row) for row in cur.fetchall()]

    def list_messages_after_index(
        self,
        conversation_id: UUID,
        message_index: int,
        *,
        include_internal: bool = False,
        exclude_subagents: bool = True,
    ) -> list[ConversationMessage]:
        """Return conversation messages newer than the supplied global index."""
        return self.list_messages(
            conversation_ids=[conversation_id],
            include_internal=include_internal,
            exclude_subagents=exclude_subagents,
            after_message_index=message_index,
        )

    def get_triggering_message_index(self, roundtrip_id: UUID) -> int:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """SELECT message_index FROM conversation_message
                   WHERE roundtrip_id = %s AND role = %s
                   ORDER BY message_index ASC LIMIT 1""",
                (roundtrip_id, ROLE_USER),
            )
            row = cur.fetchone()
            if row is None:
                raise ValueError("Roundtrip has no triggering user message")
            return row["message_index"]
