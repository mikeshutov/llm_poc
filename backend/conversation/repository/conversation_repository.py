from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Any, Optional, Sequence
from uuid import UUID

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from common.config import ROLE_ASSISTANT, ROLE_USER

from conversation.models.conversation import Conversation, ConversationMetadata
from conversation.models.llm import LlmCallRecord
from conversation.models.logs import NodeLog
from conversation.models.memory import RoundtripMemory
from conversation.models.messages import ConversationMessageKind
from conversation.models.roundtrips import (
    ConversationRoundtrip,
    ConversationRoundtripStatus,
)
from common.data import bounded_json_value
from db.connection import get_connection
from llm.conversation_model_config import DEFAULT_MODEL, DEFAULT_MODEL_PROVIDER
from personalization.tone.models import TonePreferences
from agent_runtime.constants import NodeName
from conversation.repository.message_repository import MessageRepository
from conversation.repository.node_log_repository import NodeLogRepository

if TYPE_CHECKING:
    from agent_runtime.models.orchestrator_payload import OrchestratorPayload


class ConversationRepository:
    def __init__(self, conn: psycopg.Connection | None = None):
        self._conn = conn or get_connection()
        register_vector(self._conn)
        self._message_repo = MessageRepository(self._conn)
        self._node_log_repo = NodeLogRepository(self._conn)

    def append_node_log(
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
    ):
        return self._node_log_repo.append(
            scope_type,
            scope_id,
            node_name=node_name,
            stage=stage,
            event_type=event_type,
            level=level,
            message=message,
            payload=payload,
            duration_ms=duration_ms,
            correlation_id=correlation_id,
        )

    def list_node_logs(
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
        return self._node_log_repo.list(
            scope_type,
            scope_id,
            node_name=node_name,
            stage=stage,
            event_type=event_type,
            level=level,
            after_sequence=after_sequence,
        )

    def _hydrate_roundtrip(self, row: dict[str, Any]) -> ConversationRoundtrip:
        return ConversationRoundtrip(**row)

    def create_conversation(
        self,
        user_id: str,
        metadata: ConversationMetadata | None = None,
        title: str | None = None,
    ) -> Conversation:
        metadata = metadata or ConversationMetadata()
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO conversation (user_id, metadata, title, tone_state)
                VALUES (%s, %s, %s, %s)
                RETURNING id, user_id, title, created_at, updated_at, metadata, tone_state, summary
                """,
                (
                    user_id,
                    Jsonb(metadata.model_dump(mode="json", exclude_none=True)),
                    title,
                    Jsonb({}),
                ),
            )
            row = cur.fetchone()
            assert row is not None
            conversation = Conversation(**row)

        return self.get_conversation(conversation.id) or conversation

    def create_pending_roundtrip(
        self,
        conversation_id: UUID,
        user_prompt: str,
        model_provider: Optional[str] = None,
        model: Optional[str] = None,
        roundtrip_summary: Optional[str] = None,
        roundtrip_summary_embedding: Optional[list[float]] = None,
        metadata: dict[str, Any] | None = None,
    ) -> ConversationRoundtrip:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                WITH turn_index AS (
                    UPDATE conversation
                    SET next_roundtrip_index = next_roundtrip_index + 1,
                        updated_at = now()
                    WHERE id = %s RETURNING id, next_roundtrip_index - 1 AS message_index
                )
                INSERT INTO conversation_roundtrip (conversation_id, message_index, status, roundtrip_summary, roundtrip_summary_embedding, metadata, model_provider, model)
                SELECT id, message_index, %s, %s, (%s)::vector, %s, %s, %s FROM turn_index
                RETURNING id, conversation_id, message_index, status, roundtrip_summary, roundtrip_summary_embedding, created_at, metadata, model_provider, model
                """,
                (
                    conversation_id,
                    ConversationRoundtripStatus.PENDING.value,
                    roundtrip_summary,
                    roundtrip_summary_embedding,
                    Jsonb(metadata or {}),
                    model_provider,
                    model,
                ),
            )
            row = cur.fetchone()
            assert row is not None
            roundtrip = ConversationRoundtrip(**row)
        self._message_repo.create_message(
            roundtrip.id,
            kind=ConversationMessageKind.USER,
                role=ROLE_USER,
            content=user_prompt,
        )
        return roundtrip

    def _update_roundtrip(
        self,
        roundtrip_id: UUID,
        *,
        status: ConversationRoundtripStatus,
        roundtrip_summary: Optional[str] = None,
        roundtrip_summary_embedding: Optional[list[float]] = None,
        metadata: dict[str, Any] | None = None,
        assistant_response: str | None = None,
        assistant_payload: dict[str, Any] | None = None,
        assistant_metadata: dict[str, Any] | None = None,
    ) -> ConversationRoundtrip:
        """Update a roundtrip and atomically persist an optional terminal response."""
        with self._conn.transaction():
            with self._conn.cursor(row_factory=dict_row) as cur:
                cur.execute(
                    """
                    UPDATE conversation_roundtrip
                    SET status = %s,
                        roundtrip_summary = COALESCE(%s, roundtrip_summary),
                        roundtrip_summary_embedding = COALESCE((%s)::vector, roundtrip_summary_embedding),
                        metadata = metadata || %s,
                        updated_at = now()
                    WHERE id = %s
                    RETURNING id, conversation_id, message_index, status, roundtrip_summary, roundtrip_summary_embedding, created_at, metadata, model_provider, model
                    """,
                    (
                        status.value,
                        roundtrip_summary,
                        roundtrip_summary_embedding,
                        Jsonb(metadata or {}),
                        roundtrip_id,
                    ),
                )
                row = cur.fetchone()
                assert row is not None
                roundtrip = ConversationRoundtrip(**row)
            if assistant_response is not None:
                message_metadata = assistant_metadata
                if message_metadata is None and status == ConversationRoundtripStatus.COMPLETED:
                    message_metadata = (
                        {"provider": roundtrip.model_provider, "model": roundtrip.model}
                        if roundtrip.model
                        else {}
                    )
                self._message_repo.create_message(
                    roundtrip_id,
                    kind=ConversationMessageKind.ASSISTANT,
                    role=ROLE_ASSISTANT,
                    content=assistant_response,
                    payload=assistant_payload,
                    metadata=message_metadata,
                )
        return roundtrip

    def update_roundtrip(
        self,
        roundtrip_id: UUID,
        response: str,
        payload: OrchestratorPayload,
        roundtrip_summary: Optional[str] = None,
        roundtrip_summary_embedding: Optional[list[float]] = None,
        metadata: dict[str, Any] | None = None,
        status: ConversationRoundtripStatus = ConversationRoundtripStatus.COMPLETED,
    ) -> ConversationRoundtrip:
        synthesis_payload = payload.model_dump(mode="json", exclude_none=True)
        return self._update_roundtrip(
            roundtrip_id,
            status=status,
            roundtrip_summary=roundtrip_summary,
            roundtrip_summary_embedding=roundtrip_summary_embedding,
            metadata=metadata,
            assistant_response=response if status == ConversationRoundtripStatus.COMPLETED else None,
            assistant_payload=synthesis_payload if status == ConversationRoundtripStatus.COMPLETED else None,
            assistant_metadata=None,
        )

    def fail_roundtrip(
        self,
        roundtrip_id: UUID,
        response: str,
        *,
        error: str | None = None,
    ) -> ConversationRoundtrip:
        """Persist a terminal roundtrip failure and its user-visible response."""
        metadata = {"error": True}
        if error:
            metadata["error_detail"] = error[:2_000]
        return self._update_roundtrip(
            roundtrip_id,
            status=ConversationRoundtripStatus.FAILED,
            metadata=metadata,
            assistant_response=response,
            assistant_metadata={"error": True},
        )

    def get_roundtrip(
        self,
        roundtrip_id: UUID,
        user_id: str | None = None,
    ) -> Optional[ConversationRoundtrip]:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT
                    rt.id,
                    rt.conversation_id,
                    rt.message_index,
                    rt.status,
                    rt.roundtrip_summary,
                    rt.roundtrip_summary_embedding,
                    rt.created_at,
                    rt.metadata,
                    rt.model_provider,
                    rt.model
                FROM conversation_roundtrip rt
                JOIN conversation c ON c.id = rt.conversation_id
                WHERE rt.id = %s
                  AND (CAST(%s AS text) IS NULL OR c.user_id = %s)
                """,
                (roundtrip_id, user_id, user_id),
            )
            row = cur.fetchone()
            return self._hydrate_roundtrip(row) if row else None

    def get_conversation(
        self,
        conversation_id: UUID | None = None,
        *,
        user_id: str | None = None,
    ) -> Optional[Conversation]:
        """Get a conversation by ID, or the most recently updated one for a user."""
        if (conversation_id is None) == (user_id is None):
            raise ValueError("Specify exactly one of conversation_id or user_id")

        where_clause = "c.id = %s" if conversation_id is not None else "c.user_id = %s"
        order_clause = "" if conversation_id is not None else " ORDER BY c.updated_at DESC LIMIT 1"
        lookup_id = conversation_id if conversation_id is not None else user_id
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"""
                SELECT c.id, c.user_id, c.title, c.created_at, c.updated_at, c.metadata, c.tone_state,
                       c.summary, c.summary_embedding,
                       COALESCE(cmd.provider, up.default_model_provider, %s) AS model_provider,
                       COALESCE(cmd.model, up.default_model, %s) AS model,
                       COALESCE(latest_rt.status, %s) AS status
                FROM conversation c
                LEFT JOIN conversation_model_default cmd ON cmd.conversation_id = c.id
                LEFT JOIN user_profile up ON up.user_id = c.user_id
                LEFT JOIN LATERAL (
                    SELECT rt.status
                    FROM conversation_roundtrip rt
                    WHERE rt.conversation_id = c.id
                    ORDER BY rt.message_index DESC
                    LIMIT 1
                ) latest_rt ON TRUE
                WHERE {where_clause}{order_clause}
                """,
                (
                    DEFAULT_MODEL_PROVIDER,
                    DEFAULT_MODEL,
                    ConversationRoundtripStatus.COMPLETED.value,
                    lookup_id,
                ),
            )
            row = cur.fetchone()
            return Conversation(**row) if row else None

    def list_roundtrips(
        self,
        conversation_ids: Sequence[UUID],
        limit: int | None = 50,
        after_message_index: Optional[int] = None,
        before_message_index: Optional[int] = None,
        through_message_index: Optional[int] = None,
        newest_first: bool = False,
        include_active: bool = False,
        status: ConversationRoundtripStatus | str | None = None,
    ) -> list[ConversationRoundtrip]:
        if not conversation_ids:
            return []
        with self._conn.cursor(row_factory=dict_row) as cur:
            order_direction = "DESC" if newest_first else "ASC"
            filters = ["rt.conversation_id = ANY(%s)"]
            params: list[Any] = [list(conversation_ids)]
            if after_message_index is not None:
                filters.append("rt.message_index > %s")
                params.append(after_message_index)
            if before_message_index is not None:
                filters.append("rt.message_index < %s")
                params.append(before_message_index)
            if through_message_index is not None:
                filters.append("rt.message_index <= %s")
                params.append(through_message_index)
            if status is not None:
                filters.append("rt.status = %s")
                params.append(status.value if isinstance(status, ConversationRoundtripStatus) else status)
            elif not include_active:
                filters.append("rt.status = %s")
                params.append(ConversationRoundtripStatus.COMPLETED.value)
            limit_clause = ""
            if limit is not None:
                limit_clause = " LIMIT %s"
                params.append(limit)
            cur.execute(
                f"""
                SELECT rt.id, rt.conversation_id, rt.message_index, rt.status,
                       rt.roundtrip_summary, rt.roundtrip_summary_embedding,
                       rt.created_at, rt.metadata, rt.model_provider, rt.model
                FROM conversation_roundtrip rt
                WHERE {' AND '.join(filters)}
                ORDER BY rt.message_index {order_direction}
                {limit_clause}
                """,
                params,
            )
            rows = cur.fetchall()
            roundtrips = [self._hydrate_roundtrip(r) for r in rows]
            if newest_first:
                roundtrips.reverse()
            return roundtrips

    def list_conversations(
        self,
        user_id: str,
        limit: int = 50,
        before_updated_at: str | None = None,
    ) -> list[Conversation]:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cursor_filter = ""
            params: list[Any] = [user_id]
            if before_updated_at is not None:
                cursor_filter = "AND updated_at < %s"
                params.append(before_updated_at)
            params.append(limit)
            cur.execute(
                f"""
                SELECT c.id, c.user_id, c.created_at, c.updated_at, c.metadata, c.title, c.tone_state,
                       c.summary, c.summary_embedding,
                       COALESCE(cmd.provider, up.default_model_provider, %s) AS model_provider,
                       COALESCE(cmd.model, up.default_model, %s) AS model,
                       COALESCE(latest_rt.status, %s) AS status
                FROM conversation c
                LEFT JOIN conversation_model_default cmd ON cmd.conversation_id = c.id
                LEFT JOIN user_profile up ON up.user_id = c.user_id
                LEFT JOIN LATERAL (
                    SELECT rt.status
                    FROM conversation_roundtrip rt
                    WHERE rt.conversation_id = c.id
                    ORDER BY rt.message_index DESC
                    LIMIT 1
                ) latest_rt ON TRUE
                WHERE c.user_id = %s
                  {cursor_filter}
                ORDER BY c.updated_at DESC
                LIMIT %s
                """,
                [
                    DEFAULT_MODEL_PROVIDER,
                    DEFAULT_MODEL,
                    ConversationRoundtripStatus.COMPLETED.value,
                    *params,
                ],
            )
            rows = cur.fetchall()
            return [Conversation(**r) for r in rows]

    def count_conversations(self, user_id: str) -> int:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS conversation_count
                FROM conversation
                WHERE user_id = %s
                """,
                (user_id,),
            )
            row = cur.fetchone()
            return int(row["conversation_count"]) if row else 0

    def copy_roundtrip_to_conversation(
        self,
        conversation_id: UUID,
        source_roundtrip: ConversationRoundtrip,
    ) -> ConversationRoundtrip:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                WITH turn_index AS (
                    UPDATE conversation SET next_roundtrip_index = GREATEST(next_roundtrip_index, %s + 1)
                    WHERE id = %s RETURNING id
                )
                INSERT INTO conversation_roundtrip (
                    conversation_id,
                    message_index,
                    status,
                    roundtrip_summary,
                    roundtrip_summary_embedding,
                    created_at,
                    updated_at,
                    metadata,
                    model_provider,
                    model
                )
                SELECT id, %s, %s, %s, (%s)::vector, %s, %s, %s, %s, %s FROM turn_index
                RETURNING id, conversation_id, message_index, status, roundtrip_summary, roundtrip_summary_embedding, created_at, metadata, model_provider, model
                """,
                (
                    source_roundtrip.message_index,
                    conversation_id,
                    source_roundtrip.message_index,
                    ConversationRoundtripStatus.COMPLETED.value,
                    source_roundtrip.roundtrip_summary,
                    source_roundtrip.roundtrip_summary_embedding,
                    source_roundtrip.created_at,
                    source_roundtrip.created_at,
                    Jsonb(source_roundtrip.metadata),
                    source_roundtrip.model_provider,
                    source_roundtrip.model,
                ),
            )
            row = cur.fetchone()
            assert row is not None
            copied = ConversationRoundtrip(**row)
        message_id_map: dict[UUID, UUID] = {}
        for message in self._message_repo.list_messages(source_roundtrip.id):
            copied_message = self._message_repo.create_message(
                copied.id,
                kind=message.kind,
                role=message.role,
                content=message.content,
                visibility=message.visibility,
                payload=message.payload,
                metadata=message.metadata,
                visible_evidence_ids=message.visible_evidence_ids,
                is_subagent=message.is_subagent,
                subagent_name=message.subagent_name,
                parent_message_id=(
                    message_id_map.get(message.parent_message_id)
                    if message.parent_message_id is not None
                    else None
                ),
            )
            message_id_map[message.id] = copied_message.id
        return self._hydrate_roundtrip({**row, "id": copied.id})

    def delete_roundtrip(self, roundtrip_id: UUID) -> None:
        """Delete a roundtrip and its persisted message/runtime children."""
        with self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM node_log WHERE scope_type = 'roundtrip' AND scope_id = %s",
                (roundtrip_id,),
            )
            cur.execute(
                "DELETE FROM conversation_roundtrip WHERE id = %s",
                (roundtrip_id,),
            )

    def search_memories(
        self,
        query_embedding: Sequence[float],
        conversation_ids: Sequence[UUID] | None = None,
        limit: int = 5,
        user_id: str | None = None,
    ) -> list[RoundtripMemory]:
        if conversation_ids is None:
            return self._search_roundtrip_memories(query_embedding, limit=limit, user_id=user_id)
        return self._search_message_memories(
            query_embedding,
            conversation_ids=conversation_ids,
            limit=limit,
            user_id=user_id,
        )

    def _search_roundtrip_memories(
        self,
        query_embedding: Sequence[float],
        conversation_ids: Sequence[UUID] | None = None,
        limit: int = 5,
        user_id: str | None = None,
    ) -> list[RoundtripMemory]:
        with self._conn.cursor(row_factory=dict_row) as cur:
            filters = [
                "(CAST(%s AS text) IS NULL OR c.user_id = %s)",
                "rt.roundtrip_summary_embedding IS NOT NULL",
                "BTRIM(COALESCE(rt.roundtrip_summary, '')) <> ''",
            ]
            params: list[Any] = [user_id, user_id]
            if conversation_ids:
                filters.insert(0, "rt.conversation_id = ANY(%s)")
                params.insert(0, list(conversation_ids))
            params.extend([list(query_embedding), max(1, limit)])
            cur.execute(
                f"""
                SELECT
                    rt.conversation_id,
                    rt.id AS roundtrip_id,
                    rt.message_index,
                    rt.roundtrip_summary,
                    rt.created_at,
                    (rt.roundtrip_summary_embedding <-> (%s)::vector) AS relevance_score
                FROM conversation_roundtrip rt
                JOIN conversation c ON c.id = rt.conversation_id
                WHERE {' AND '.join(filters)}
                ORDER BY rt.roundtrip_summary_embedding <-> (%s)::vector ASC
                LIMIT %s
                """,
                [list(query_embedding), *params[:-2], list(query_embedding), params[-1]],
            )
            rows = cur.fetchall()
            memories = []
            for row in rows:
                memories.append(RoundtripMemory(
                    conversation_id=row['conversation_id'],
                    roundtrip_id=row['roundtrip_id'],
                    message_index=row['message_index'],
                    roundtrip_summary=row['roundtrip_summary'],
                    created_at=str(row['created_at']),
                    relevance_score=float(row['relevance_score']),
                    messages=self._message_repo.list_messages(row["roundtrip_id"], include_internal=True),
                ))
            return memories

    def _search_message_memories(
        self,
        query_embedding: Sequence[float],
        conversation_ids: Sequence[UUID] | None = None,
        limit: int = 5,
        user_id: str | None = None,
    ) -> list[RoundtripMemory]:
        """Search individual message embeddings, then return complete roundtrips."""
        with self._conn.cursor(row_factory=dict_row) as cur:
            filters = [
                "cm.embedding IS NOT NULL",
                "(CAST(%s AS text) IS NULL OR c.user_id = %s)",
            ]
            params: list[Any] = [user_id, user_id]
            if conversation_ids:
                filters.append("rt.conversation_id = ANY(%s)")
                params.append(list(conversation_ids))
            params.extend([list(query_embedding), max(1, limit)])
            cur.execute(
                f"""
                SELECT matched_message_id, roundtrip_id, conversation_id,
                       message_index, roundtrip_summary, created_at, relevance_score
                FROM (
                    SELECT
                        cm.id AS matched_message_id,
                        cm.roundtrip_id,
                        rt.conversation_id,
                        rt.message_index,
                        rt.roundtrip_summary,
                        rt.created_at,
                        (cm.embedding <-> (%s)::vector) AS relevance_score,
                        ROW_NUMBER() OVER (
                            PARTITION BY cm.roundtrip_id
                            ORDER BY cm.embedding <-> (%s)::vector ASC
                        ) AS message_rank
                    FROM conversation_message cm
                    JOIN conversation_roundtrip rt ON rt.id = cm.roundtrip_id
                    JOIN conversation c ON c.id = rt.conversation_id
                    WHERE {' AND '.join(filters)}
                ) ranked_messages
                WHERE message_rank = 1
                ORDER BY relevance_score ASC
                LIMIT %s
                """,
                [list(query_embedding), list(query_embedding), *params[:-2], params[-1]],
            )
            rows = cur.fetchall()

        results: list[RoundtripMemory] = []
        for row in rows:
            roundtrip = self._hydrate_roundtrip({
                "id": row["roundtrip_id"],
                "conversation_id": row["conversation_id"],
                "message_index": row["message_index"],
                "roundtrip_summary": row["roundtrip_summary"],
                "created_at": row["created_at"],
            })
            results.append(RoundtripMemory(
                conversation_id=roundtrip.conversation_id,
                roundtrip_id=roundtrip.id,
                message_index=roundtrip.message_index,
                roundtrip_summary=roundtrip.roundtrip_summary or "",
                created_at=str(roundtrip.created_at),
                relevance_score=float(row["relevance_score"]),
                messages=self._message_repo.list_messages(roundtrip.id, include_internal=True),
                matched_message_id=row["matched_message_id"],
            ))
        return results

    def delete_conversation(self, conversation_id: str, user_id: str) -> bool:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                DELETE
                FROM conversation
                WHERE id = %s
                and user_id = %s
                """,
                (conversation_id, user_id),
            )
            return cur.rowcount > 0

    def update_conversation(
        self,
        conversation_id: UUID,
        *,
        title: str | None = None,
        tone_state: TonePreferences | None = None,
        summary: str | None = None,
        summary_embedding: Optional[list[float]] = None,
    ) -> bool:
        """Update mutable conversation metadata in one operation."""
        updates: list[str] = []
        params: list[Any] = []
        if title is not None:
            updates.append("title = %s")
            params.append(title)
        if tone_state is not None:
            updates.append("tone_state = %s")
            params.append(Jsonb(tone_state.model_dump(mode="json", exclude_none=True)))
        if summary is not None:
            updates.extend(("summary = %s", "summary_embedding = (%s)::vector"))
            params.extend((summary, summary_embedding))
        if not updates:
            return False
        params.append(conversation_id)
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                f"""
                UPDATE conversation
                SET {', '.join(updates)}, updated_at = now()
                WHERE id = %s
                """,
                params,
            )
            return cur.rowcount > 0

    def record_llm_usage(self, **kwargs) -> LlmCallRecord:
        metadata = dict(kwargs.get("metadata") or {})
        payload = {
            "kind": "llm_call",
            "model_scope": kwargs.get("agent") or "",
            "agent": kwargs.get("agent"),
            "stage": kwargs.get("stage"),
            "callsite": kwargs.get("callsite", ""),
            "model": kwargs.get("model", ""),
            "input_tokens": kwargs.get("input_tokens", 0),
            "output_tokens": kwargs.get("output_tokens", 0),
            "total_tokens": kwargs.get("total_tokens", 0),
            "cached_input_tokens": kwargs.get("cached_input_tokens", 0),
            "computed_input_cost": str(kwargs.get("computed_input_cost", 0)),
            "computed_output_cost": str(kwargs.get("computed_output_cost", 0)),
            "computed_total_cost": str(kwargs.get("computed_total_cost", 0)),
            "metadata": metadata,
        }
        roundtrip_id = kwargs.get("roundtrip_id")
        if roundtrip_id:
            self.append_node_log(
                "roundtrip",
                roundtrip_id,
            node_name=kwargs.get("node_name") or kwargs.get("stage") or kwargs.get("agent") or "llm",
                stage=kwargs.get("stage") or "",
                event_type="llm_call",
                message="LLM call completed",
                payload=payload,
                duration_ms=metadata.get("latency_ms"),
            )
        return LlmCallRecord(
            id=UUID(int=0), conversation_id=kwargs.get("conversation_id"), roundtrip_id=roundtrip_id,
            user_id=kwargs.get("user_id"), agent=kwargs.get("agent"), stage=kwargs.get("stage"),
            callsite=kwargs.get("callsite", ""), model=kwargs.get("model", ""),
            input_tokens=kwargs.get("input_tokens", 0), output_tokens=kwargs.get("output_tokens", 0),
            total_tokens=kwargs.get("total_tokens", 0), cached_input_tokens=kwargs.get("cached_input_tokens", 0),
            input_price_per_million_tokens=kwargs.get("input_price_per_million_tokens", Decimal(0)),
            output_price_per_million_tokens=kwargs.get("output_price_per_million_tokens", Decimal(0)),
            computed_input_cost=kwargs.get("computed_input_cost", Decimal(0)),
            computed_output_cost=kwargs.get("computed_output_cost", Decimal(0)),
            computed_total_cost=kwargs.get("computed_total_cost", Decimal(0)), metadata=metadata,
            created_at="", updated_at="",
        )
