from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from common.data import bounded_json_value, sanitize_for_json_storage
from agent_runtime.models.agent_checkpoint import AgentToolResult


def serialize_tool_payload(value: Any, *, max_bytes: int) -> Any:
    """Pass checkpoint handoffs through whole; bound ordinary tool output."""
    payload = value.model_dump() if isinstance(value, BaseModel) else value
    # Follow the canonical envelopes used by tool and conversation storage.
    # The model-facing projection passes the response dictionary directly.
    for field in ("output_payload", "result"):
        if isinstance(payload, dict):
            payload = payload.get(field, payload)
    if isinstance(payload, dict) and AgentToolResult.model_fields.keys() <= payload.keys():
        return sanitize_for_json_storage(value)
    return bounded_json_value(value, max_bytes=max_bytes)
