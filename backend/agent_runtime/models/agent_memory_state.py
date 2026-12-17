from __future__ import annotations

from dataclasses import dataclass, field

from agent_runtime.models.agent_checkpoint import CheckpointState


@dataclass
class AgentMemoryState:
    """Mutable working memory owned by one agent execution."""

    checkpoints: CheckpointState = field(default_factory=CheckpointState)
    checkpoint_history_index: int = 0
    scratchpad: str = ""
    released_tool_call_ids: list[str] = field(default_factory=list)
    evidence_refs: dict[str, str] = field(default_factory=dict)
