from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from common.data import bounded_json_value, sanitize_for_json_storage
from agent_runtime.models.agent_checkpoint import AgentToolResult
from agent_runtime.models.orchestrator_payload import OrchestratorPayload


def serialize_tool_payload(value: Any, *, max_bytes: int) -> Any:
    if isinstance(value, OrchestratorPayload):
        return sanitize_for_json_storage(value)

    payload = value.model_dump() if isinstance(value, BaseModel) else value
    for field in ("output_payload", "result"):
        if isinstance(payload, dict):
            payload = payload.get(field, payload)
    if isinstance(payload, dict) and {"checkpoints", "relevant_evidence", "scratchpad", "final_answer", "artifacts"} <= payload.keys():
        return sanitize_for_json_storage(value)
    return bounded_json_value(value, max_bytes=max_bytes)
