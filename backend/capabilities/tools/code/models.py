from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


MAX_CODE_LENGTH = 100_000
MAX_TIMEOUT_SECONDS = 60


class FileInputSource(StrEnum):
    WORKSPACE = "workspace"
    ARTIFACT = "artifact"


class CodeInputFile(BaseModel):
    name: str = Field(..., min_length=1, description="The workspace or managed artifact file name.")
    type: FileInputSource = Field(..., description="Whether to resolve the file from the conversation workspace or managed artifacts.")


class CodeExecuteArgs(BaseModel):
    code: str = Field(..., min_length=1, max_length=MAX_CODE_LENGTH, description="Python code to execute in the isolated sandbox.")
    timeout_seconds: int = Field(default=10, ge=1, le=MAX_TIMEOUT_SECONDS, description="Maximum execution time in seconds.")
    input_files: list[CodeInputFile] = Field(default_factory=list, max_length=50, description="Optional files to copy into /workspace before execution.")


class CodeExecutionResult(BaseModel):
    message: str = "Code execution completed."
    files: list[str] = Field(default_factory=list)
    exit_code: int | None = None
    timed_out: bool = False
    sandbox: Literal["docker"] = "docker"
    error: str = ""


__all__ = [
    "CodeExecuteArgs",
    "CodeExecutionResult",
    "CodeInputFile",
    "FileInputSource",
]
