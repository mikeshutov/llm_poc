from __future__ import annotations

from typing import Sequence
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from conversation.models.messages import ConversationMessageKind
from db.connection import get_connection
from common.scoped_ids import ScopedIdRepository
from retrieval.evidence import EvidenceView


class EvidenceRepository:
    def __init__(self, conn: psycopg.Connection | None = None):
        self._conn = conn or get_connection()
        self._scoped_id_repository = ScopedIdRepository(self._conn)

    def get_by_ids(
        self,
        evidence_ids: Sequence[str],
        *,
        user_id: str,
    ) -> dict[str, EvidenceView]:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id is required for evidence lookup")
        user_id = user_id.strip()
        normalized_ids = list(dict.fromkeys(
            value.strip() for value in evidence_ids
            if isinstance(value, str) and value.strip()
        ))
        if not normalized_ids:
            return {}
        resolved = self._scoped_id_repository.resolve_to_canonical(
            "evidence",
            normalized_ids,
            user_id=user_id,
        )
        parsed_ids: list[UUID] = []
        for value in resolved.values():
            try:
                parsed_ids.append(UUID(value))
            except (ValueError, AttributeError):
                continue
        if not parsed_ids:
            return {}

        evidence_by_id: dict[str, EvidenceView] = {}
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT cm.payload
                FROM conversation_message cm
                JOIN conversation_roundtrip rt ON rt.id = cm.roundtrip_id
                JOIN conversation c ON c.id = rt.conversation_id
                WHERE cm.kind = %s
                  AND (CAST(%s AS text) IS NULL OR c.user_id = %s)
                """,
                (ConversationMessageKind.TOOL_RESULT.value, user_id, user_id),
            )
            rows = cur.fetchall()
        for row in rows:
            payload = row.get("payload") if isinstance(row, dict) else None
            for raw in payload.get("evidence", []) if isinstance(payload, dict) else []:
                    try:
                        evidence = EvidenceView.model_validate(raw)
                    except Exception:
                        continue
                    try:
                        canonical_id = str(evidence.canonical_id or evidence.id)
                        evidence_uuid = UUID(canonical_id)
                    except ValueError:
                        continue
                    if evidence_uuid in parsed_ids:
                        for requested_id, resolved_id in resolved.items():
                            if resolved_id == canonical_id and requested_id not in evidence_by_id:
                                evidence_by_id[requested_id] = evidence
        return evidence_by_id
