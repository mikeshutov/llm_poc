from __future__ import annotations

from typing import Optional
from uuid import UUID

from psycopg.rows import dict_row

from conversation.models.roundtrips import RoundtripFeedback
from db.connection import get_connection


class RoundtripFeedbackRepository:
    """Persistence operations for feedback attached to a completed roundtrip."""

    def __init__(self, conn=None):
        self._conn = conn or get_connection()

    def get(self, roundtrip_id: UUID) -> Optional[RoundtripFeedback]:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT id, roundtrip_id, met_expectation, reason, expected_answer, created_at, model
                FROM roundtrip_feedback
                WHERE roundtrip_id = %s
                """,
                (roundtrip_id,),
            )
            row = cur.fetchone()
            return RoundtripFeedback(**row) if row else None

    def upsert(
        self,
        roundtrip_id: UUID,
        met_expectation: bool,
        reason: Optional[str] = None,
        expected_answer: Optional[str] = None,
        model: Optional[str] = None,
    ) -> RoundtripFeedback:
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO roundtrip_feedback (roundtrip_id, met_expectation, reason, expected_answer, model)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (roundtrip_id)
                DO UPDATE SET
                    met_expectation = EXCLUDED.met_expectation,
                    reason = EXCLUDED.reason,
                    expected_answer = EXCLUDED.expected_answer,
                    model = EXCLUDED.model
                RETURNING id, roundtrip_id, met_expectation, reason, expected_answer, created_at, model
                """,
                (roundtrip_id, met_expectation, reason, expected_answer, model),
            )
            row = cur.fetchone()
            assert row is not None
            return RoundtripFeedback(**row)
