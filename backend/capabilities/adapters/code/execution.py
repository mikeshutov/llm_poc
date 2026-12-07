from __future__ import annotations

import io
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Literal
from uuid import uuid4

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from agent_runtime.context import current_agent_state
from assets.files.storage import conversation_workspace_path
from assets.repository.asset_repository import AssetRepository
from common.config import ANONYMOUS_OWNER, UTF8_ENCODING
from capabilities.registry.constants import (
    TOOL_NAME_CODE_EXECUTE,
    TOOL_RESULT_TYPE_CODE_EXECUTION,
)
from retrieval.evidence import EvidenceView, ToolResult


DEFAULT_IMAGE = "python:3.12-slim"
MAX_CODE_LENGTH = 100_000
MAX_TIMEOUT_SECONDS = 60
MAX_OUTPUT_LENGTH = 20_000


class CodeInputFile(BaseModel):
    name: str = Field(..., min_length=1, description="The workspace or managed artifact file name.")
    type: Literal["workspace", "artifact"] = Field(
        ..., description="Whether to resolve the file from the conversation workspace or managed artifacts."
    )


class CodeExecuteArgs(BaseModel):
    code: str = Field(
        ...,
        min_length=1,
        max_length=MAX_CODE_LENGTH,
        description="Python code to execute in the isolated sandbox.",
    )
    timeout_seconds: int = Field(
        default=10,
        ge=1,
        le=MAX_TIMEOUT_SECONDS,
        description="Maximum execution time in seconds.",
    )
    input_files: list[CodeInputFile] = Field(
        default_factory=list,
        max_length=50,
        description=(
            "Optional files to copy into /workspace before execution. "
            "Specify each file by its name and type (workspace or artifact); the system resolves storage."
        ),
    )


class CodeExecutionResult(BaseModel):
    language: Literal["python"] = "python"
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    timed_out: bool = False
    sandbox: str = "docker"
    error: str = ""


def _truncate(value: str | bytes) -> str:
    if isinstance(value, bytes):
        value = value.decode(UTF8_ENCODING, errors="replace")
    if len(value) <= MAX_OUTPUT_LENGTH:
        return value
    return value[:MAX_OUTPUT_LENGTH] + "\n[output truncated]"


def _copy_workspace_from_container(container_name: str, destination: Path) -> str:
    archived = subprocess.run(
        ["docker", "exec", container_name, "tar", "-C", "/workspace", "-cf", "-", "."],
        capture_output=True,
        timeout=30,
        check=False,
    )
    if archived.returncode != 0:
        return archived.stderr.decode(UTF8_ENCODING, errors="replace")

    destination.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(fileobj=io.BytesIO(archived.stdout), mode="r:") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                target = (destination / member.name).resolve()
                target.relative_to(destination.resolve())
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    continue
                with target.open("wb") as output:
                    output.write(source.read())
    except (OSError, tarfile.TarError, ValueError) as exc:
        return str(exc)
    return ""


def _workspace_input_paths(
    workspace: Path | None,
    input_files: list[CodeInputFile],
) -> tuple[list[tuple[Path, str]], str]:
    if not input_files:
        return [], ""
    active_state = current_agent_state.get()
    user_id = active_state.execution_context.user_profile.user_id if active_state is not None else None
    root = workspace.resolve() if workspace is not None else None
    artifact_files: dict[str, Path] | None = None
    selected: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for input_file in input_files:
        file_name = input_file.name
        source_kind = input_file.type
        if not file_name or file_name != file_name.strip() or "\\" in file_name:
            return [], f"Invalid input file name: '{file_name}'."
        relative = Path(file_name)
        if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            return [], f"Input file must remain inside its source directory: '{file_name}'."
        normalized = relative.as_posix()
        seen_key = f"{source_kind}:{normalized}"
        if seen_key in seen:
            continue
        if source_kind == "artifact":
            if len(relative.parts) != 1:
                return [], f"Artifact input must be a managed file name: '{file_name}'."
            if artifact_files is None:
                artifact_files = {
                    file.name: Path(file.storage_path).resolve()
                    for file in AssetRepository().list_files(user_id=user_id)
                    if Path(file.storage_path).is_file()
                }
            source = artifact_files.get(relative.name)
            destination_name = f"artifacts/{normalized}"
            if source is None:
                return [], f"Managed artifact does not exist: '{file_name}'."
        else:
            if root is None:
                return [], "A conversation workspace is required for workspace input files."
            source = (root / relative).resolve()
            try:
                source.relative_to(root)
            except ValueError:
                return [], f"Workspace input file must remain inside the workspace: '{file_name}'."
            destination_name = normalized
        if not source.is_file():
            return [], f"Input file does not exist: '{file_name}'."
        seen.add(seen_key)
        selected.append((source, destination_name))
    return selected, ""


def _copy_workspace_into_container(
    container_name: str,
    selected_files: list[tuple[Path, str]],
) -> str:
    if not selected_files:
        return ""

    archive_buffer = io.BytesIO()
    try:
        with tarfile.open(fileobj=archive_buffer, mode="w:") as archive:
            for source, relative_name in selected_files:
                archive.add(source, arcname=relative_name, recursive=False)
    except (OSError, tarfile.TarError) as exc:
        return str(exc)

    copied = subprocess.run(
        ["docker", "exec", "--interactive", container_name, "tar", "-C", "/workspace", "-xf", "-"],
        input=archive_buffer.getvalue(),
        capture_output=True,
        timeout=30,
        check=False,
    )
    if copied.returncode != 0:
        return copied.stderr.decode(UTF8_ENCODING, errors="replace")
    return ""


def _conversation_workspace() -> Path | None:
    active_state = current_agent_state.get()
    active_user_id = active_state.execution_context.user_profile.user_id if active_state is not None else None
    active_conversation_id = active_state.execution_context.conversation_id if active_state is not None else None
    user_id = (active_user_id or ANONYMOUS_OWNER).strip()
    conversation_id = (active_conversation_id or "").strip()
    if (
        not user_id
        or user_id in {".", ".."}
        or any(char in user_id for char in "/\\")
        or not conversation_id
        or conversation_id in {".", ".."}
        or any(char in conversation_id for char in "/\\")
    ):
        return None
    workspace = conversation_workspace_path(conversation_id, user_id=user_id).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def _run_python_in_docker(
    code: str,
    timeout_seconds: int,
    workspace_path: Path | None = None,
    input_files: list[CodeInputFile] | None = None,
) -> CodeExecutionResult:
    image = os.getenv("CODE_EXECUTION_DOCKER_IMAGE", DEFAULT_IMAGE).strip() or DEFAULT_IMAGE
    selected_files, input_error = _workspace_input_paths(workspace_path, input_files or [])
    if input_error:
        return CodeExecutionResult(error=input_error)
    container_name = f"code-execution-{uuid4().hex}"
    with tempfile.TemporaryDirectory(prefix="code-execution-") as sandbox:
        sandbox_path = Path(sandbox)
        execution_workspace = workspace_path or sandbox_path
        create_command = [
            "docker", "create",
            "--name", container_name,
            "--network", "none",
            "--read-only",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
            "--tmpfs", "/workspace:rw,nosuid,nodev,size=64m,mode=1777",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", "64",
            "--memory", "128m",
            "--cpus", "0.5",
            "--user", "65532:65532",
            "--workdir", "/workspace",
            image,
            "sleep", "3600",
        ]
        command_kwargs = {
            "capture_output": True,
            "text": True,
            "encoding": UTF8_ENCODING,
            "errors": "replace",
            "check": False,
        }
        created = False
        try:
            created_result = subprocess.run(create_command, **command_kwargs)
            if created_result.returncode != 0:
                return CodeExecutionResult(
                    stderr=_truncate(created_result.stderr or ""),
                    exit_code=created_result.returncode,
                    error="Unable to create the code sandbox.",
                )
            created = True

            started = subprocess.run(
                ["docker", "start", container_name],
                **command_kwargs,
            )
            if started.returncode != 0:
                return CodeExecutionResult(
                    stderr=_truncate(started.stderr or ""),
                    exit_code=started.returncode,
                    error="Unable to start the code sandbox.",
                )

            input_error = _copy_workspace_into_container(container_name, selected_files)
            if input_error:
                return CodeExecutionResult(
                    stderr=_truncate(input_error),
                    error="Unable to prepare selected workspace files.",
                )

            try:
                completed = subprocess.run(
                    ["docker", "exec", "--interactive", container_name, "python", "-I", "-S", "-"],
                    input=code,
                    timeout=timeout_seconds,
                    **command_kwargs,
                )
            except subprocess.TimeoutExpired as exc:
                subprocess.run(["docker", "kill", container_name], **command_kwargs)
                return CodeExecutionResult(
                    stdout=_truncate(exc.stdout or ""),
                    stderr=_truncate(exc.stderr or ""),
                    timed_out=True,
                    error=f"Code execution exceeded the {timeout_seconds}-second timeout.",
                )

            workspace_error = _copy_workspace_from_container(container_name, execution_workspace)
            if workspace_error:
                return CodeExecutionResult(
                    stdout=_truncate(completed.stdout or ""),
                    stderr=_truncate(workspace_error or completed.stderr or ""),
                    exit_code=completed.returncode,
                    error="Unable to collect code execution files.",
                )

            return CodeExecutionResult(
                stdout=_truncate(completed.stdout or ""),
                stderr=_truncate(completed.stderr or ""),
                exit_code=completed.returncode,
                error="" if completed.returncode == 0 else "Code execution failed.",
            )
        except FileNotFoundError:
            return CodeExecutionResult(error="Docker is not available to run the code sandbox.")
        except OSError as exc:
            return CodeExecutionResult(error=f"Unable to start the code sandbox: {exc}")
        finally:
            if created:
                subprocess.run(["docker", "rm", "-f", container_name], **command_kwargs)


@tool(
    TOOL_NAME_CODE_EXECUTE,
    args_schema=CodeExecuteArgs,
    description=(
        "Execute Python code in an isolated Docker sandbox with no network access, "
        "resource limits, and a conversation-scoped workspace mounted at /workspace. "
        "Use input_files to explicitly copy selected workspace files or managed artifacts into the sandbox. "
        "Files written under /workspace persist for the current conversation. Returns "
        "stdout, stderr, exit code, and timeout status."
    ),
)
def code_execute(
    code: str,
    timeout_seconds: int = 10,
    input_files: list[CodeInputFile] | None = None,
) -> ToolResult:
    result = _run_python_in_docker(
        code,
        timeout_seconds,
        _conversation_workspace(),
        input_files,
    )
    summary = (
        result.error
        or f"Python sandbox exited with code {result.exit_code}."
    )
    evidence = EvidenceView(
        summary=summary,
        source=TOOL_NAME_CODE_EXECUTE,
        type=TOOL_RESULT_TYPE_CODE_EXECUTION,
        metadata=result.model_dump(mode="json"),
        data={
            "item_id": f"python-execution-{result.exit_code}-{result.timed_out}",
            "title": "Sandboxed Python execution",
        })
    return ToolResult(result=result, evidence=[evidence])


__all__ = [
    "CodeExecutionResult",
    "CodeExecuteArgs",
    "CodeInputFile",
    "code_execute",
]




