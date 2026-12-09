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
    root_payload = payload
    # Follow the canonical envelopes used by tool and conversation storage.
    # The model-facing projection passes the response dictionary directly.
    for field in ("output_payload", "result"):
        if isinstance(payload, dict):
            payload = payload.get(field, payload)
    if isinstance(payload, dict) and AgentToolResult.model_fields.keys() <= payload.keys():
        return sanitize_for_json_storage(value)
    projected = bounded_json_value(value, max_bytes=max_bytes)

    # Conversation result blocks are rendered as the assistant response. Keep
    # their content lossless; generic tool payload strings remain bounded.
    if isinstance(root_payload, dict) and isinstance(projected, dict):
        original_blocks = root_payload.get("result")
        projected_blocks = projected.get("result")
        if isinstance(original_blocks, list) and isinstance(projected_blocks, list):
            for original, projected_block in zip(original_blocks, projected_blocks):
                if isinstance(original, dict) and isinstance(projected_block, dict) and "content" in original:
                    projected_block["content"] = original["content"]
    return projected
