from __future__ import annotations

from enum import StrEnum
from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb
from pydantic import BaseModel

from common.config import ROLE_ASSISTANT, ROLE_TOOL
from common.constants import JSON_MODE
from common.data import bounded_json_value
from agent_runtime.tool_payload import serialize_tool_payload
from common.signatures import build_signature
from retrieval.evidence import EvidenceView, ToolResult
from agent_runtime.models.plan import Plan, PlanStep
from capabilities.registry.repository.models import ToolCall
from agent_runtime.models.agent_question import (
    AgentQuestionAnswer,
    QUESTION_TOOL_ANSWERED_STATUS,
    QUESTION_TOOL_NAME,
)
from conversation.models.messages import ConversationMessage, ConversationMessageKind, ConversationMessageVisibility


def _optional_uuid(value: Any) -> UUID | None:
    if value is None:
        return None
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None


class MessageToolRepository:
    """Access tool activity stored as ordered conversation messages."""

    def __init__(self, repository=None):
        if repository is None:
            from conversation.repository.repo_factory import get_message_repo
            repository = get_message_repo()
        elif hasattr(repository, "_message_repo"):
            repository = repository._message_repo
        self._repo = repository

    @property
    def connection(self):
        return self._repo.connection

    @staticmethod
    def _sanitize_for_storage(value: Any) -> Any:
        return bounded_json_value(value, max_bytes=16_000)

    @classmethod
    def _evidence_for_storage(cls, evidence: Any) -> list[dict[str, Any]]:
        result = []
        for item in evidence or []:
            if isinstance(item, EvidenceView):
                item = item.storage_payload()
            elif isinstance(item, BaseModel):
                item = item.model_dump(mode=JSON_MODE)
            elif isinstance(item, dict):
                item = dict(item)
            result.append(cls._sanitize_for_storage(item))
        return result

    def append_tool_call(self, roundtrip_id: UUID, plan: Plan | None, step: PlanStep, *, input_payload=None,
                         output_payload=None, evidence=None, status=None, error_message=None, duration_ms=None,
                         is_subagent: bool = False, subagent_name: str | None = None) -> UUID:
        sanitized_input = self._sanitize_for_storage(step.args if input_payload is None else input_payload)
        output = serialize_tool_payload(output_payload, max_bytes=16_000) if output_payload is not None else None
        if isinstance(output, dict):
            output.pop("evidence", None)
        request_hash = build_signature({"tool_name": step.tool, "input": sanitized_input})
        message_metadata = {"tool_name": step.tool}
        request_message = self._repo.create_message(
            roundtrip_id, kind=ConversationMessageKind.TOOL_CALL, role=ROLE_ASSISTANT,
            visibility=ConversationMessageVisibility.INTERNAL,
            content=f"{step.tool}: {step.hypothesis or step.plan}".strip(),
            payload={
                "tool_name": step.tool, "input_payload": sanitized_input,
                "request_hash": request_hash,
                "plan_id": self._sanitize_for_storage(plan.db_id if plan else None),
                "plan_step_id": self._sanitize_for_storage(step.db_id),
                "provider_tool_call_id": step.id,
                "step_index": step.step_index,
                "goal": step.plan, "hypothesis": step.hypothesis,
                "call_metadata": self._sanitize_for_storage(step.metadata),
            }, metadata=message_metadata,
            is_subagent=is_subagent,
            subagent_name=subagent_name,
        )
        result_message = self._repo.create_message(
            roundtrip_id, kind=ConversationMessageKind.TOOL_RESULT, role=ROLE_TOOL,
            visibility=ConversationMessageVisibility.INTERNAL,
            # The result is represented by the structured evidence payload;
            # repeating the call hypothesis in content duplicates the tool
            # call when the message stream is converted for the LLM.
            content="",
            payload={
                "tool_name": step.tool, "input_payload": sanitized_input, "output_payload": output,
                "evidence": self._evidence_for_storage(evidence),
                "error_message": error_message,
                "status": status or ("completed" if output is not None else "pending"),
                "duration_ms": duration_ms, "request_hash": request_hash,
                "plan_id": self._sanitize_for_storage(plan.db_id if plan else None),
                "plan_step_id": self._sanitize_for_storage(step.db_id),
                "provider_tool_call_id": step.id,
                "step_index": step.step_index, "goal": step.plan, "hypothesis": step.hypothesis,
                "call_metadata": self._sanitize_for_storage(step.metadata),
            }, metadata=message_metadata, parent_message_id=request_message.id,
            is_subagent=is_subagent,
            subagent_name=subagent_name,
        )
        return result_message.id

    def set_visible_evidence(self, tool_result_ids: list[UUID], evidence_ids: list[str]) -> None:
        """Persist prompt visibility for exact reviewed results; preserve source records."""
        if not tool_result_ids:
            return
        with self._repo._conn.cursor() as cur:
            cur.execute(
                """
                UPDATE conversation_message
                SET visible_evidence_ids = %s
                WHERE id = ANY(%s) AND kind = %s
                  AND visible_evidence_ids IS NULL
                """,
                (evidence_ids, tool_result_ids, ConversationMessageKind.TOOL_RESULT.value),
            )

    def complete_question_tool_response(
        self,
        roundtrip_id: UUID,
        answers: list[AgentQuestionAnswer],
    ) -> bool:
        result_payload = {
            "tool_name": QUESTION_TOOL_NAME,
            "status": QUESTION_TOOL_ANSWERED_STATUS,
            "questions": [answer.model_dump(mode=JSON_MODE) for answer in answers],
        }
        messages = self._repo.list_messages(roundtrip_id, include_internal=True)
        for message in reversed(messages):
            if message.kind != ConversationMessageKind.TOOL_RESULT:
                continue
            if message.payload.get("tool_name") != QUESTION_TOOL_NAME:
                continue
            payload = dict(message.payload)
            payload["output_payload"] = result_payload
            payload["status"] = "completed"
            with self._repo._conn.cursor() as cursor:
                cursor.execute(
                    "UPDATE conversation_message SET payload = %s WHERE id = %s",
                    (Jsonb(payload), message.id),
                )
            return True
        return False

    class ListType(StrEnum):
        RESULT_MESSAGES = "result_messages"
        CALLS = "calls"
        RESULTS = "results"

    def list_tool_messages(
        self,
        *,
        type: ListType,
        roundtrip_id: UUID | None = None,
        message_ids: list[UUID] | None = None,
    ) -> list[ConversationMessage] | list[ToolCall] | list[ToolResult]:
        """List tool activity with one selector and a type-specific projection."""
        if type == self.ListType.RESULT_MESSAGES:
            if roundtrip_id is None or message_ids is not None:
                raise ValueError("result_messages requires roundtrip_id")
            messages = [
                message
                for message in self._repo.list_messages(roundtrip_id, include_internal=True)
                if message.kind == ConversationMessageKind.TOOL_RESULT
            ]
            return messages

        if message_ids is None or roundtrip_id is not None:
            raise ValueError(f"{type} requires message_ids")
        messages = self._tool_messages_for_ids(message_ids)
        calls = [self._tool_call_from_message(message) for message in messages]
        if type == self.ListType.CALLS:
            return calls
        if type != self.ListType.RESULTS:
            raise ValueError(f"Unknown tool message type: {type}")
        return [self._tool_result_from_call(message, call) for message, call in zip(messages, calls)]

    def _tool_messages_for_ids(self, message_ids: list[UUID]):
        if not message_ids:
            return []
        with self._repo._conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM conversation_message WHERE id = ANY(%s) AND kind = %s",
                (message_ids, ConversationMessageKind.TOOL_RESULT.value),
            )
            messages = [ConversationMessage(**row) for row in cur.fetchall()]
        by_id = {message.id: message for message in messages}
        return [by_id[message_id] for message_id in message_ids if message_id in by_id]

    @staticmethod
    def _tool_call_from_message(message) -> ToolCall:
        payload = message.payload
        return ToolCall(
            id=message.id, roundtrip_id=message.roundtrip_id, plan_id=_optional_uuid(payload.get("plan_id")),
            plan_step_id=_optional_uuid(payload.get("plan_step_id")), step_index=payload.get("step_index"),
            tool_name=payload.get("tool_name", ""), request_hash=payload.get("request_hash", ""),
            status=payload.get("status", ""), input_payload=payload.get("input_payload") or {},
            output_payload=payload.get("output_payload"), error_message=payload.get("error_message"),
            duration_ms=payload.get("duration_ms"), goal=payload.get("goal"),
            hypothesis=payload.get("hypothesis", ""), call_metadata=payload.get("call_metadata") or {},
            summary=payload.get("summary"), created_at=message.created_at,
        )

    def _tool_result_from_call(self, message: ConversationMessage, call: ToolCall) -> ToolResult:
        payload = call.output_payload if isinstance(call.output_payload, dict) else {}
        stored_evidence = message.payload.get("evidence", [])
        evidence: list[EvidenceView] = []
        for item in stored_evidence if isinstance(stored_evidence, list) else []:
            try:
                evidence.append(EvidenceView.model_validate(item))
            except Exception:
                continue

        # Output payloads are persisted as JSON, so validate the complete
        # result after restoring evidence models. This keeps the repository
        # boundary typed and prevents dicts leaking into orchestration code.
        result_payload = dict(payload)
        result_payload.update({
            "visible_evidence_ids": message.visible_evidence_ids,
            "tool_call_id": call.id,
            "plan_step_id": call.plan_step_id,
            "tool_name": call.tool_name,
            "hypothesis": call.hypothesis,
            "call_metadata": call.call_metadata,
            "evidence": evidence,
        })
        try:
            return ToolResult.model_validate(result_payload)
        except Exception:
            return ToolResult(
                visible_evidence_ids=message.visible_evidence_ids,
                result=payload,
                tool_call_id=call.id,
                plan_step_id=call.plan_step_id,
                tool_name=call.tool_name,
                hypothesis=call.hypothesis,
                call_metadata=call.call_metadata,
                evidence=evidence,
            )
