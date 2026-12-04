from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field

EVALUATION_STATUS_SATISFIED: Final[Literal["SATISFIED"]] = "SATISFIED"
EVALUATION_STATUS_PARTIAL_BUT_SUFFICIENT: Final[Literal["PARTIAL_BUT_SUFFICIENT"]] = "PARTIAL_BUT_SUFFICIENT"
EVALUATION_STATUS_RETRYABLE: Final[Literal["RETRYABLE"]] = "RETRYABLE"
EVALUATION_STATUS_TERMINAL: Final[Literal["TERMINAL"]] = "TERMINAL"
TERMINAL_EVALUATION_STATUSES: Final[frozenset[str]] = frozenset({
    EVALUATION_STATUS_SATISFIED,
    EVALUATION_STATUS_PARTIAL_BUT_SUFFICIENT,
    EVALUATION_STATUS_TERMINAL,
})

EvaluationStatus = Literal[
    "SATISFIED",
    "PARTIAL_BUT_SUFFICIENT",
    "RETRYABLE",
    "TERMINAL",
]


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: EvaluationStatus = EVALUATION_STATUS_RETRYABLE
    relevant_evidence: list[str] = Field(
        ...,
        description="Evidence references shown in context that directly support the evaluation. Use an empty list when none are relevant.",
    )
    missing_information: list[str] = Field(default_factory=list)
