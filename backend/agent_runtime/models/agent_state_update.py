from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TextReplacement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    old_text: str
    new_text: str


class AgentStateUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scratchpad_append: str | None = None
    scratchpad_replacements: list[TextReplacement] = Field(default_factory=list)
    release_tool_call_ids: list[str] = Field(default_factory=list)
    retain_evidence_ids: list[str] = Field(default_factory=list)
    checkpoint_note: str | None = None
    task_completed: bool = False
    compact: bool = False

    @field_validator("checkpoint_note")
    @classmethod
    def validate_note(cls, value):
        if value is not None and (not value.strip() or "\n" in value or "\r" in value):
            raise ValueError("checkpoint_note must be a non-empty single line")
        return value
