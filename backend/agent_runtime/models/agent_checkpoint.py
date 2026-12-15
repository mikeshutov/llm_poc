from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RelevantEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(description="The evidence reference shown in context, for example ev_16.")
    relevance: str = Field(description="A brief source-grounded finding, figure, or gap worth retaining. Include useful numbers and units, not just 'relevant'.")

    @field_validator("id", "relevance")
    @classmethod
    def nonempty_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Evidence ID and relevance must not be blank.")
        return value


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    relevant_evidence: list[RelevantEvidence] = Field(default_factory=list, description="Selected evidence since the last checkpoint, pairing each ID with a concise relevant finding.")
    note: str | None = Field(default=None, description="Optional concise progress, finding, or decision.")
    task_completed: bool = Field(default=False, description="Set true on the final checkpoint when the assigned task is complete.")

    @property
    def relevant_evidence_count(self) -> int:
        return len(self.relevant_evidence)

    @property
    def checkpoint(self) -> str:
        findings = [f"{item.relevance} [{item.id}]" for item in self.relevant_evidence]
        return "\n".join(([self.note] if self.note else []) + findings) or "Task completed."

    @field_validator("note")
    @classmethod
    def single_line(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or "\n" in value or "\r" in value:
            raise ValueError("Checkpoint notes must be non-empty single lines.")
        return value

    @field_validator("relevant_evidence")
    @classmethod
    def unique_ids(cls, values: list[RelevantEvidence]) -> list[RelevantEvidence]:
        return list({value.id: value for value in values}.values())

    @model_validator(mode="after")
    def has_content(self) -> "Checkpoint":
        if not self.relevant_evidence and not self.note and not self.task_completed:
            raise ValueError("Provide relevant evidence, a checkpoint note, or task_completed=true.")
        return self


class CheckpointState(BaseModel):
    """Canonical structured checkpoints for one agent execution; text is derived."""
    model_config = ConfigDict(extra="forbid")
    entries: list[Checkpoint] = Field(default_factory=list)

    @property
    def relevant_evidence(self) -> list[RelevantEvidence]:
        return list({item.id: item for entry in self.entries for item in entry.relevant_evidence}.values())

    @property
    def task_completed(self) -> bool:
        return any(entry.task_completed for entry in self.entries)

    def render(self) -> str:
        notes = list(dict.fromkeys(entry.note for entry in self.entries if entry.note))
        findings = [f"{item.relevance} [{item.id}]" for item in self.relevant_evidence]
        return "\n".join(notes + findings) or ("Task completed." if self.task_completed else "")


class AgentToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoints: str
    relevant_evidence: list[RelevantEvidence]
    scratchpad: str
    final_answer: str | None = None
    artifacts: list["AgentArtifact"] = Field(default_factory=list)


class AgentArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    artifact_id: str
    name: str
    mime_type: str | None = None
    url: str | None = None


AgentToolResult.model_rebuild()
