from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from agent_runtime.models.agent_checkpoint import Checkpoint, CheckpointState, RelevantEvidence


@dataclass
class AgentMemoryState:
    """Mutable working memory owned by one agent execution."""

    checkpoints: CheckpointState = field(default_factory=CheckpointState)
    checkpoint_history_index: int = 0
    scratchpad: str = ""
    evidence_refs: dict[str, str] = field(default_factory=dict)

    def apply_scratchpad_update(self, replacements: Iterable[object], append: str | None) -> list[str]:
        errors: list[str] = []
        for replacement in replacements:
            if replacement.old_text not in self.scratchpad:
                errors.append(
                    "Scratchpad replacement target was not found: "
                    + repr(replacement.old_text)
                )
                continue
            self.scratchpad = self.scratchpad.replace(
                replacement.old_text,
                replacement.new_text,
                1,
            )
        if append:
            self.scratchpad += append
        return errors

    def known_evidence(self) -> dict[str, RelevantEvidence]:
        return {item.id: item for item in self.checkpoints.relevant_evidence}

    def add_checkpoint(self, checkpoint: Checkpoint) -> None:
        self.checkpoints.entries.append(checkpoint)

    def mark_checkpoint_history_processed(self, message_count: int) -> None:
        self.checkpoint_history_index = message_count
