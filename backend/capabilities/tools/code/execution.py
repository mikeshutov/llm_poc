from __future__ import annotations

from pathlib import Path

from langchain_core.tools import tool

from agent_runtime.context import current_agent_state
from assets.files.storage import conversation_workspace_path
from assets.models import AssetOrigin
from assets.repository.asset_repository import AssetRepository
from common.config import ANONYMOUS_OWNER
from capabilities.tools.code.models import CodeExecuteArgs, CodeExecutionResult, CodeInputFile, FileInputSource
from capabilities.tools.code.sandbox import SandboxCodeExecutor
from capabilities.registry.constants import TOOL_NAME_CODE_EXECUTE, TOOL_RESULT_TYPE_CODE_EXECUTION
from retrieval.evidence import EvidenceView, ToolResult


def _conversation_workspace() -> Path | None:
    active_state = current_agent_state.get()
    active_user_id = active_state.execution_context.user_profile.user_id if active_state is not None else None
    active_conversation_id = active_state.execution_context.conversation_id if active_state is not None else None
    user_id = (active_user_id or ANONYMOUS_OWNER).strip()
    conversation_id = (active_conversation_id or "").strip()
    if not user_id or user_id in {".", ".."} or any(char in user_id for char in "/\\") or not conversation_id or conversation_id in {".", ".."} or any(char in conversation_id for char in "/\\"):
        return None
    workspace = conversation_workspace_path(conversation_id, user_id=user_id).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


def _workspace_input_paths(workspace: Path | None, input_files: list[CodeInputFile]) -> tuple[list[tuple[Path, str]], str]:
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
        seen_key = f"{source_kind.value}:{normalized}"
        if seen_key in seen:
            continue
        if source_kind is FileInputSource.ARTIFACT:
            if len(relative.parts) != 1:
                return [], f"Artifact input must be a managed file name: '{file_name}'."
            if artifact_files is None:
                artifact_files = {file.name: Path(file.storage_path).resolve() for file in AssetRepository().list_files(user_id=user_id, origin=AssetOrigin.GENERATED) if Path(file.storage_path).is_file()}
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


@tool(
    TOOL_NAME_CODE_EXECUTE,
    args_schema=CodeExecuteArgs,
    description="Execute Python code in an isolated Docker sandbox with no network access, resource limits, and a conversation-scoped workspace mounted at /workspace.",
)
def code_execute(code: str, timeout_seconds: int = 10, input_files: list[CodeInputFile] | None = None) -> ToolResult:
    workspace = _conversation_workspace()
    selected_files, input_error = _workspace_input_paths(workspace, input_files or [])
    result = CodeExecutionResult(error=input_error) if input_error else SandboxCodeExecutor().execute(code, timeout_seconds, workspace or Path.cwd(), selected_files)
    summary = result.error or result.message
    evidence = EvidenceView(summary=summary, source=TOOL_NAME_CODE_EXECUTE, type=TOOL_RESULT_TYPE_CODE_EXECUTION, metadata={"files": result.files, "exit_code": result.exit_code, "timed_out": result.timed_out}, data={"item_id": f"python-execution-{result.exit_code}-{result.timed_out}", "title": "Sandboxed Python execution"})
    return ToolResult(result=result, evidence=[evidence])


__all__ = ["CodeExecutionResult", "CodeExecuteArgs", "CodeInputFile", "FileInputSource", "SandboxCodeExecutor", "code_execute"]
