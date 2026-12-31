from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row

from db.connection import get_connection
from common.config import UTF8_ENCODING
from jobs.models import Job, JobPlanStatus, JobRun, JobRunStatus, JobSchedule
from agent_runtime.models.plan import Plan
from capabilities.registry.repository.plan_repository import PlanRepository


class JobRepository:
    def __init__(self, conn: psycopg.Connection | None = None):
        self._conn = conn or get_connection()
        self._plan_repository = PlanRepository(self._conn)

    @staticmethod
    def _job_from_row(row: dict[str, Any]) -> Job:
        payload = dict(row)
        payload["schedule"] = JobSchedule(
            days_of_week=payload.pop("days_of_week"),
            run_time=payload.pop("run_time"),
            timezone=payload.pop("timezone"),
        )
        if payload.get("plan") is not None:
            payload["plan"] = Plan.model_validate(payload["plan"])
        return Job.model_validate(payload)

    @staticmethod
    def _job_columns() -> str:
        return """jobs.id, jobs.user_id, jobs.name, jobs.prompt, jobs.current_plan_id,
                       COALESCE(plans.version, 1) AS plan_version,
                       COALESCE(plans.created_at, jobs.created_at) AS plan_generated_at,
                       jobs.plan_status, jobs.plan_prompt_hash,
                       jobs.enabled, jobs.days_of_week, jobs.run_time,
                       jobs.timezone, jobs.next_execution_at,
                       jobs.created_at, jobs.updated_at"""

    def _get_job_row(self, cur, job_id: UUID, user_id: str) -> dict[str, Any] | None:
        cur.execute(
            f"""SELECT {self._job_columns()}
                FROM jobs
                LEFT JOIN plans ON plans.id = jobs.current_plan_id
                WHERE jobs.id = %s AND jobs.user_id = %s""",
            (job_id, user_id),
        )
        return cur.fetchone()

    @staticmethod
    def _run_from_row(row: dict[str, Any]) -> JobRun:
        return JobRun.model_validate(row)

    @staticmethod
    def _require_user_id(user_id: str) -> str:
        resolved_user_id = user_id.strip()
        if not resolved_user_id:
            raise ValueError("user_id is required")
        return resolved_user_id

    @staticmethod
    def _prompt_hash(prompt: str) -> str:
        return sha256(prompt.encode(UTF8_ENCODING)).hexdigest()

    def create_job(
        self,
        *,
        user_id: str,
        name: str,
        prompt: str,
        schedule: JobSchedule,
        next_execution_at: datetime,
        enabled: bool = False,
    ) -> Job:
        resolved_user_id = self._require_user_id(user_id)
        if not name.strip():
            raise ValueError("name is required")
        if not prompt.strip():
            raise ValueError("prompt is required")
        if enabled:
            raise ValueError("cannot enable a job without a valid plan")

        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO jobs (
                    user_id, name, prompt,
                    plan_status, plan_prompt_hash, enabled, days_of_week, run_time, timezone,
                    next_execution_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    resolved_user_id,
                    name.strip(),
                    prompt.strip(),
                    JobPlanStatus.FAILED.value,
                    self._prompt_hash(prompt.strip()),
                    False,
                    schedule.days_of_week,
                    schedule.run_time,
                    schedule.timezone,
                    next_execution_at,
                ),
            )
            row = cur.fetchone()
            assert row is not None
            job_id = row["id"]
            job_row = self._get_job_row(cur, job_id, resolved_user_id)
            assert job_row is not None
            return self._job_from_row(job_row)

    def get_job(self, job_id: UUID, *, user_id: str) -> Job | None:
        resolved_user_id = self._require_user_id(user_id)
        with self._conn.cursor(row_factory=dict_row) as cur:
            row = self._get_job_row(cur, job_id, resolved_user_id)
            return self._job_from_row(row) if row else None

    def list_jobs(self, user_id: str, *, enabled: bool | None = None) -> list[Job]:
        resolved_user_id = self._require_user_id(user_id)
        sql = f"SELECT {self._job_columns()} FROM jobs LEFT JOIN plans ON plans.id = jobs.current_plan_id WHERE jobs.user_id = %s"
        params: list[Any] = [resolved_user_id]
        if enabled is not None:
            sql += " AND enabled = %s"
            params.append(enabled)
        sql += " ORDER BY name ASC, created_at ASC"
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            return [self._job_from_row(row) for row in cur.fetchall()]

    def list_due_jobs(self, *, now: datetime) -> list[Job]:
        """List jobs eligible for the scheduler's current enqueue pass."""
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        with self._conn.cursor(row_factory=dict_row) as cur:
            columns = self._job_columns()
            cur.execute(
                f"""
                SELECT {columns}
                FROM jobs
                LEFT JOIN plans ON plans.id = jobs.current_plan_id
                WHERE jobs.enabled = TRUE
                  AND jobs.plan_status = 'ready'
                  AND jobs.next_execution_at <= %s
                ORDER BY next_execution_at ASC, id ASC
                """,
                (now,),
            )
            return [self._job_from_row(row) for row in cur.fetchall()]

    def update_job(
        self,
        job_id: UUID,
        *,
        user_id: str,
        name: str,
        prompt: str,
        schedule: JobSchedule,
        next_execution_at: datetime,
        enabled: bool,
    ) -> Job | None:
        resolved_user_id = self._require_user_id(user_id)
        if not name.strip() or not prompt.strip():
            raise ValueError("name and prompt are required")
        current_job = self.get_job(job_id, user_id=resolved_user_id)
        if current_job is None:
            return None
        resolved_prompt = prompt.strip()
        prompt_changed = self._prompt_hash(resolved_prompt) != current_job.plan_prompt_hash
        if enabled and (
            prompt_changed
            or current_job.plan_status != JobPlanStatus.READY
            or current_job.current_plan_id is None
        ):
            raise ValueError("cannot enable a job until its plan is regenerated")
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                UPDATE jobs
                SET name = %s, prompt = %s, enabled = %s,
                    plan_status = CASE WHEN %s THEN 'stale' ELSE plan_status END,
                    days_of_week = %s, run_time = %s, timezone = %s,
                    next_execution_at = %s,
                    updated_at = now()
                WHERE id = %s AND user_id = %s
                RETURNING id
                """,
                (name.strip(), resolved_prompt, enabled, prompt_changed, schedule.days_of_week,
                 schedule.run_time, schedule.timezone, next_execution_at, job_id, resolved_user_id),
            )
            row = cur.fetchone()
            return self.get_job(job_id, user_id=resolved_user_id) if row else None

    def replace_plan(self, job_id: UUID, *, user_id: str, plan: Plan) -> Job | None:
        resolved_user_id = self._require_user_id(user_id)
        if not plan.steps:
            raise ValueError("plan must contain at least one step")
        current_job = self.get_job(job_id, user_id=resolved_user_id)
        if current_job is None:
            return None
        next_version = current_job.plan_version if current_job.current_plan_id is None else current_job.plan_version + 1
        prompt_hash = self._prompt_hash(current_job.prompt)
        plan_id = self._plan_repository.save_job_plan(
            job_id=job_id,
            user_id=resolved_user_id,
            plan=plan,
            version=next_version,
            prompt_hash=prompt_hash,
        )
        with self._conn.cursor() as cur:
            cur.execute(
                """
                UPDATE jobs
                SET current_plan_id = %s, plan_status = 'ready',
                    plan_prompt_hash = %s, updated_at = now()
                WHERE id = %s AND user_id = %s
                """,
                (plan_id, prompt_hash, job_id, resolved_user_id),
            )
        return self.get_job(job_id, user_id=resolved_user_id)

    def toggle_enabled(self, job_id: UUID, *, user_id: str) -> bool:
        """Toggle an owned job, rejecting the transition when its plan is invalid."""
        resolved_user_id = self._require_user_id(user_id)
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                UPDATE jobs
                SET enabled = NOT enabled, updated_at = now()
                WHERE id = %s
                  AND user_id = %s
                  AND (
                      enabled = TRUE
                      OR (
                          plan_status = 'ready'
                          AND current_plan_id IS NOT NULL
                          AND EXISTS (
                              SELECT 1 FROM plans
                              WHERE plans.id = jobs.current_plan_id
                                AND jsonb_typeof(plans.steps) = 'array'
                                AND jsonb_array_length(plans.steps) > 0
                          )
                      )
                  )
                RETURNING enabled
                """,
                (job_id, resolved_user_id),
            )
            row = cur.fetchone()
            if row is not None:
                return row["enabled"]
            cur.execute("SELECT 1 FROM jobs WHERE id = %s AND user_id = %s", (job_id, resolved_user_id))
            if cur.fetchone() is None:
                return False
            raise ValueError("cannot enable a job until its plan is regenerated")

    def _create_job_run(
        self,
        job_id: UUID,
        *,
        user_id: str,
        scheduled_for: datetime,
        require_enabled: bool,
    ) -> JobRun:
        resolved_user_id = self._require_user_id(user_id)
        if scheduled_for.tzinfo is None:
            raise ValueError("scheduled_for must be timezone-aware")
        deduplication_key = f"{job_id}:{scheduled_for.astimezone(timezone.utc).isoformat()}"
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO job_runs (job_id, scheduled_for, deduplication_key)
                SELECT id, %s, %s FROM jobs
                WHERE id = %s AND user_id = %s
                  AND plan_status = 'ready'
                  AND (%s = FALSE OR enabled = TRUE)
                ON CONFLICT (job_id, scheduled_for) DO UPDATE
                    SET job_id = EXCLUDED.job_id
                RETURNING id, job_id, scheduled_for, status, queue_message_id,
                          deduplication_key, created_at, updated_at
                """,
                (scheduled_for, deduplication_key, job_id, resolved_user_id, require_enabled),
            )
            row = cur.fetchone()
            if row is None:
                raise ValueError("job is not found, disabled, or has no ready plan")
            return self._run_from_row(row)

    def create_job_run(self, job_id: UUID, *, user_id: str, scheduled_for: datetime) -> JobRun:
        """Create an occurrence for the scheduler; the job must be enabled."""
        return self._create_job_run(
            job_id,
            user_id=user_id,
            scheduled_for=scheduled_for,
            require_enabled=True,
        )

    def create_manual_job_run(self, job_id: UUID, *, user_id: str, scheduled_for: datetime) -> JobRun:
        """Create an explicit manual occurrence; disabled jobs are allowed."""
        return self._create_job_run(
            job_id,
            user_id=user_id,
            scheduled_for=scheduled_for,
            require_enabled=False,
        )

    def claim_due_job_run(
        self,
        *,
        job_id: UUID,
        scheduled_for: datetime,
        next_execution_at: datetime,
    ) -> JobRun | None:
        """Atomically advance a due job and create its enqueueable run."""
        if scheduled_for.tzinfo is None or next_execution_at.tzinfo is None:
            raise ValueError("scheduled timestamps must be timezone-aware")
        if next_execution_at <= scheduled_for:
            raise ValueError("next_execution_at must be after scheduled_for")
        deduplication_key = f"{job_id}:{scheduled_for.astimezone(timezone.utc).isoformat()}"
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                WITH claimed AS (
                    UPDATE jobs
                    SET next_execution_at = %s, updated_at = now()
                    WHERE id = %s
                      AND enabled = TRUE
                      AND plan_status = 'ready'
                      AND next_execution_at = %s
                    RETURNING id
                )
                INSERT INTO job_runs (job_id, scheduled_for, deduplication_key)
                SELECT id, %s, %s FROM claimed
                ON CONFLICT (job_id, scheduled_for) DO UPDATE
                    SET job_id = EXCLUDED.job_id
                RETURNING id, job_id, scheduled_for, status, queue_message_id,
                          deduplication_key, created_at, updated_at
                """,
                (next_execution_at, job_id, scheduled_for, scheduled_for, deduplication_key),
            )
            row = cur.fetchone()
            return self._run_from_row(row) if row else None

    def update_run_status(
        self,
        run_id: UUID,
        *,
        user_id: str,
        status: JobRunStatus,
        queue_message_id: str | None = None,
    ) -> JobRun | None:
        resolved_user_id = self._require_user_id(user_id)
        with self._conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                UPDATE job_runs
                SET status = %s, queue_message_id = COALESCE(%s, queue_message_id), updated_at = now()
                WHERE id = %s
                  AND EXISTS (
                      SELECT 1 FROM jobs
                      WHERE jobs.id = job_runs.job_id AND jobs.user_id = %s
                  )
                RETURNING id, job_id, scheduled_for, status, queue_message_id,
                          deduplication_key, created_at, updated_at
                """,
                (status.value, queue_message_id, run_id, resolved_user_id),
            )
            row = cur.fetchone()
            return self._run_from_row(row) if row else None
