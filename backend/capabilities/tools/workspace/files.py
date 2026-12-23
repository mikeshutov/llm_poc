from __future__ import annotations

import mimetypes
import re
import shutil
from pathlib import Path
from enum import Enum
from uuid import UUID

from langchain_core.tools import tool
from pydantic import BaseModel, Field, model_validator

from agent_runtime.context import current_agent_state
from assets.files.storage import conversation_workspace_path, scoped_file_path
from assets.files.urls import static_file_url
from assets.files.file_types import FileType, TEXT_CONTENT_FILE_TYPES, WORKSPACE_FILE_TYPES
from assets.files.models import FileListResult
from assets.files.writer import normalize_file_format, write_file
from assets.models import AssetOrigin, AssetType
from assets.repository.asset_repository import AssetRepository
from assets.repository.asset_chunk_repository import AssetChunkRepository
from common.config import ANONYMOUS_OWNER, UTF8_ENCODING
from common.tokenization import count_tokens
from llm.clients.embeddings import embed_text
from capabilities.registry.constants import (
    TOOL_NAME_FILE_DELETE,
    TOOL_NAME_FILE_EDIT,
    TOOL_NAME_FILE_SEARCH,
    TOOL_NAME_FILE_READ,
    TOOL_NAME_FILE_WRITE,
    TOOL_NAME_FILE_PROMOTE,
    TOOL_RESULT_TYPE_WORKSPACE_FILE,
)
from retrieval.evidence import EvidenceView, ToolResult


_MAX_READ_CHARS = 200_000


class WorkspaceFileNameArgs(BaseModel):
    file_name: str = Field(..., min_length=1, description="The name of a file in the root of the current conversation workspace.")


class WorkspaceWriteArgs(WorkspaceFileNameArgs):
    content: str = Field(default="", description="UTF-8 text content to write. Known document formats and arbitrary source-code extensions are supported.")
    overwrite: bool = Field(default=False, description="Whether to replace an existing file.")


class WorkspaceReadOptions(BaseModel):
    regex: str | None = Field(
        default=None,
        min_length=1,
        description="Optional case-insensitive regular expression for targeted paragraph matching.",
    )
    start_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based first line to return, inclusive.",
    )
    end_line: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based last line to return, inclusive.",
    )
    max_chars: int = Field(
        default=_MAX_READ_CHARS,
        ge=1,
        le=_MAX_READ_CHARS,
        description="Maximum number of characters to return after selecting the line range.",
    )


class WorkspaceReadArgs(WorkspaceFileNameArgs):
    options: WorkspaceReadOptions | None = Field(
        default=None,
        description="Optional line, size, and paragraph matching options. Without options, the complete UTF-8 text is returned.",
    )


class WorkspaceEditArgs(WorkspaceFileNameArgs):
    find: str = Field(..., min_length=1, description="Exact text to replace.")
    replace: str = ""
    replace_all: bool = False


class FileScope(str, Enum):
    WORKSPACE = "workspace"
    ARTIFACT = "artifact"
    UPLOADED = "uploaded"
    ALL = "all"


class FileSearchArgs(BaseModel):
    regex: str | None = Field(
        default=None,
        min_length=1,
        description="Regular expression matched against workspace or artifact file names and text contents.",
    )
    query: str | None = Field(
        default=None,
        min_length=1,
        description="Natural-language query for embedding search over uploaded/internal files.",
    )
    asset_id: str | None = Field(
        default=None,
        min_length=1,
        description="Optional uploaded file UUID to restrict semantic search to one file.",
    )
    scope: FileScope = Field(
        default="all",
        description="Search workspace files, managed artifacts, uploaded files, or all supported sources.",
    )
    search_file_contents: bool = Field(
        default=True,
        description="Apply the regular expression to searchable text-file contents when true; matching files return metadata only.",
    )

    @model_validator(mode="after")
    def require_search_input(self) -> "FileSearchArgs":
        if not self.regex and not self.query:
            raise ValueError("Provide regex for workspace/artifact search or query for uploaded-file semantic search.")
        if self.scope == FileScope.UPLOADED and not self.query:
            raise ValueError("Uploaded-file search requires query.")
        return self


class WorkspacePromoteArgs(BaseModel):
    file_names: list[str] = Field(
        ...,
        min_length=1,
        description="One or more workspace file names to copy into managed files.",
    )


def _workspace_root() -> Path:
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
        raise ValueError("A current conversation is required for workspace file access.")
    root = conversation_workspace_path(conversation_id, user_id=user_id).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_file_name(file_name: str) -> Path:
    if not file_name.strip() or file_name != file_name.strip():
        raise ValueError("A workspace file name is required.")
    candidate = Path(file_name)
    if candidate.is_absolute() or candidate.name != file_name or file_name in {".", ".."}:
        raise ValueError("Workspace file operations accept a file name, not a path.")
    root = _workspace_root()
    resolved = (root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError("Workspace path must remain inside the conversation workspace.")
    return resolved


def _relative(path: Path) -> str:
    return path.relative_to(_workspace_root()).as_posix()


def _read_searchable_text(path: Path) -> str | None:
    extension = path.suffix.lstrip(".").casefold()
    if extension in {file_type.value for file_type in TEXT_CONTENT_FILE_TYPES}:
        try:
            return path.read_text(encoding=UTF8_ENCODING)
        except (OSError, UnicodeError):
            return None
    mime_type = mimetypes.guess_type(path.name)[0] or ""
    if mime_type.startswith(("image/", "audio/", "video/")) or mime_type in {
        "application/pdf",
        "application/zip",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }:
        return None
    try:
        raw = path.read_bytes()
        if b"\x00" in raw:
            return None
        return raw.decode(UTF8_ENCODING)
    except (OSError, UnicodeError):
        return None


def _matching_paragraphs(text: str, pattern: re.Pattern[str]) -> list[dict[str, object]]:
    """Return complete blank-line-delimited paragraphs containing a match."""
    matches: list[dict[str, object]] = []
    lines = text.splitlines()
    paragraph_lines: list[str] = []
    paragraph_start = 1

    def flush(end_line: int) -> None:
        if not paragraph_lines:
            return
        paragraph = "\n".join(paragraph_lines).strip()
        if paragraph and pattern.search(paragraph):
            matches.append({
                "text": paragraph,
                "start_line": paragraph_start,
                "end_line": end_line,
            })

    for line_number, line in enumerate(lines, start=1):
        if line.strip():
            if not paragraph_lines:
                paragraph_start = line_number
            paragraph_lines.append(line)
            continue
        flush(line_number - 1)
        paragraph_lines = []
    flush(len(lines))
    return matches


def _result(
    path: Path,
    operation: str,
    *,
    content: str | None = None,
    items: list[str] | None = None,
    matches: list[dict[str, object]] | None = None,
) -> ToolResult:
    workspace_root = _workspace_root()
    try:
        relative = _relative(path) if path != workspace_root else ""
        is_workspace_file = True
    except ValueError:
        relative = path.name
        is_workspace_file = False
    summary = (
        f"Workspace file {operation}: {relative}"
        if is_workspace_file and relative
        else f"Workspace files {operation}."
        if is_workspace_file
        else f"Managed file {operation}: {relative}"
    )
    payload = {
        "path": relative,
        "workspace": str(path.parent if path != workspace_root else path),
        "operation": operation,
    }
    if content is not None:
        payload["content"] = content
    if items is not None:
        payload["files"] = items
    if matches is not None:
        payload["matches"] = matches
    evidence = EvidenceView(
        summary=summary,
        source=operation,
        type=TOOL_RESULT_TYPE_WORKSPACE_FILE,
        metadata={"path": relative, "workspace": str(workspace_root), "operation": operation},
        data={
            "title": relative or "Workspace files",
        })
    return ToolResult(result=payload, evidence=[evidence])


@tool(TOOL_NAME_FILE_WRITE, args_schema=WorkspaceWriteArgs, description="Write UTF-8 text to a file in the current conversation workspace, including arbitrary source-code extensions.")
def file_write(
    file_name: str,
    content: str = "",
    overwrite: bool = False,
) -> ToolResult:
    target = _safe_file_name(file_name)
    if target.exists() and not overwrite:
        raise ValueError(f"Workspace file already exists: '{file_name}'. Set overwrite=true to replace it.")
    file_format = FileType.TXT
    if target.suffix:
        try:
            _, file_format = normalize_file_format(
                target.name,
                supported_types=WORKSPACE_FILE_TYPES,
            )
        except ValueError:
            # Workspace files can contain source code in any text-based
            # language; unknown extensions such as .go remain UTF-8 text.
            file_format = FileType.TXT
    write_file(target, content, file_format)
    return _result(
        target,
        "written",
    )


@tool(
    TOOL_NAME_FILE_READ,
    args_schema=WorkspaceReadArgs,
    description="Read the complete UTF-8 contents of a known workspace or managed file, with optional line ranges and regex paragraph matching.",
)
def file_read(
    file_name: str,
    options: WorkspaceReadOptions | None = None,
) -> ToolResult:
    target = _safe_file_name(file_name)
    if not target.is_file():
        active_state = current_agent_state.get()
        user_id = active_state.execution_context.user_profile.user_id if active_state is not None else None
        managed_files = [
            *AssetRepository().list_files(user_id=user_id, origin=AssetOrigin.GENERATED),
            *AssetRepository().list_files(user_id=user_id, origin=AssetOrigin.DERIVED),
        ]
        managed_file = next((file for file in managed_files if file.name == file_name), None)
        if managed_file is None:
            raise ValueError(f"Workspace or managed file does not exist: '{file_name}'.")
        target = Path(managed_file.storage_path)
    read_options = options or WorkspaceReadOptions()
    pattern = None
    if read_options.regex:
        try:
            pattern = re.compile(read_options.regex, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"Invalid file read regular expression: {exc}") from exc
    if (
        read_options.start_line is not None
        and read_options.end_line is not None
        and read_options.end_line < read_options.start_line
    ):
        raise ValueError("end_line must be greater than or equal to start_line.")
    lines = target.read_text(encoding=UTF8_ENCODING).splitlines(keepends=True)
    start_index = (read_options.start_line - 1) if read_options.start_line is not None else 0
    end_index = read_options.end_line if read_options.end_line is not None else len(lines)
    content = "".join(lines[start_index:end_index])[: read_options.max_chars]
    matches = _matching_paragraphs("".join(lines), pattern) if pattern is not None else []
    if read_options.start_line is not None:
        matches = [match for match in matches if match["end_line"] >= read_options.start_line]
    if read_options.end_line is not None:
        matches = [match for match in matches if match["start_line"] <= read_options.end_line]
    for match in matches:
        match["text"] = str(match["text"])[: read_options.max_chars]
    result = _result(target, "read", content=content, matches=matches or None)
    if read_options.regex:
        result.result["regex"] = read_options.regex
    return result


@tool(TOOL_NAME_FILE_EDIT, args_schema=WorkspaceEditArgs, description="Apply an exact text replacement to a named file in the current conversation workspace.")
def file_edit(
    file_name: str,
    find: str,
    replace: str = "",
    replace_all: bool = False,
) -> ToolResult:
    target = _safe_file_name(file_name)
    if not target.is_file():
        result = _result(target, "not_found")
        result.result.update({
            "matched": False,
            "message": f"Workspace file does not exist; file was unchanged: '{file_name}'.",
        })
        return result
    original = target.read_text(encoding=UTF8_ENCODING)
    occurrences = original.count(find)
    if occurrences == 0:
        result = _result(target, "not_found")
        result.result.update({
            "matched": False,
            "message": "The requested text was not found; the file was unchanged.",
        })
        return result
    target.write_text(original.replace(find, replace, -1 if replace_all else 1), encoding=UTF8_ENCODING)
    return _result(
        target,
        "edited",
    )


@tool(
    TOOL_NAME_FILE_SEARCH,
    args_schema=FileSearchArgs,
    description="Search workspace and managed files by regex, or uploaded/internal files semantically with a natural-language query. Use file_read for complete workspace or artifact contents.",
)
def file_search(
    regex: str | None = None,
    query: str | None = None,
    asset_id: str | None = None,
    scope: FileScope = FileScope.ALL,
    search_file_contents: bool = True,
) -> ToolResult:
    if not regex and not query:
        raise ValueError("Provide regex for workspace/artifact search or query for uploaded-file semantic search.")
    if scope == FileScope.UPLOADED and not query:
        raise ValueError("Uploaded-file search requires query.")
    pattern = None
    if regex:
        try:
            pattern = re.compile(regex, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"Invalid file search regular expression: {exc}") from exc

    matches: list[dict[str, object]] = []
    if pattern is not None and scope in {FileScope.WORKSPACE, FileScope.ALL}:
        directory = _workspace_root()
        for item in directory.rglob("*"):
            if not item.is_file():
                continue
            relative = _relative(item)
            name_matches = bool(pattern.search(relative))
            content_matches = search_file_contents and bool(
                (text := _read_searchable_text(item)) is not None and pattern.search(text)
            )
            if name_matches or content_matches:
                text = _read_searchable_text(item)
                matches.append({
                    "name": relative,
                    "type": "workspace",
                    "description": None,
                    "source_url": None,
                    "line_count": len(text.splitlines()) if text is not None else None,
                    "token_count": count_tokens(text) if text is not None else None,
                    "headings": [line.removeprefix("# ").strip() for line in (text or "").splitlines() if line.startswith("# ")],
                })

    if pattern is not None and scope in {FileScope.ARTIFACT, FileScope.ALL}:
        active_state = current_agent_state.get()
        user_id = active_state.execution_context.user_profile.user_id if active_state is not None else None
        managed_files = [
            *AssetRepository().list_files(user_id=user_id, origin=AssetOrigin.GENERATED),
            *AssetRepository().list_files(user_id=user_id, origin=AssetOrigin.DERIVED),
        ]
        for file in managed_files:
            name_matches = bool(pattern.search(file.name))
            content_matches = False
            if search_file_contents:
                text = _read_searchable_text(Path(file.storage_path))
                if text is not None:
                    content_matches = bool(pattern.search(text))
            if name_matches or content_matches:
                file_metadata = dict(file.metadata or {})
                match = {
                    "name": file.name,
                    "type": "artifact",
                    "file_id": str(file.id),
                    "mime_type": file.mime_type,
                    "description": file_metadata.get("description"),
                    "source_url": file_metadata.get("source_url"),
                    "line_count": file_metadata.get("line_count"),
                    "token_count": file_metadata.get("token_count"),
                    "headings": file_metadata.get("headings", []),
                    "download_url": static_file_url(file.storage_path),
                }
                matches.append(match)

    if query and scope in {FileScope.UPLOADED, FileScope.ALL}:
        parsed_asset_id = None
        if asset_id:
            try:
                parsed_asset_id = UUID(asset_id)
            except ValueError as exc:
                raise ValueError(f"Invalid uploaded asset_id '{asset_id}'.") from exc
        active_state = current_agent_state.get()
        user_id = active_state.execution_context.user_profile.user_id if active_state is not None else None
        uploaded_results = AssetChunkRepository().search_assets(
            query_embedding=embed_text(query),
            asset_id=parsed_asset_id,
            asset_type=AssetType.FILE.value,
            origin=AssetOrigin.UPLOADED.value,
            user_id=user_id,
        )
        for result in uploaded_results:
            matches.append({
                "name": result["asset_name"],
                "type": "uploaded",
                "file_id": str(result["asset_id"]),
                "mime_type": result.get("mime_type"),
                "content": result.get("content", ""),
                "source_url": result.get("url"),
                "download_url": static_file_url(result.get("storage_path") or ""),
            })

    matches.sort(key=lambda item: (str(item["type"]), str(item["name"]).casefold()))
    evidence = [
        EvidenceView(
            summary=(
                str(item.get("content", "")).strip()
                if item["type"] == "uploaded" and item.get("content")
                else f"Found {item['type']} file: {item['name']}"
            ),
            source=TOOL_NAME_FILE_SEARCH,
            type="file",
            metadata=item,
            data={
                "title": item["name"],
                "urls": [{"url": item["download_url"]}] if item.get("download_url") else [],
            },
        )
        for item in matches
    ]
    return ToolResult(
        result={"files": matches, "scope": scope.value, "regex": regex, "query": query},
        evidence=evidence,
    )


@tool(TOOL_NAME_FILE_DELETE, args_schema=WorkspaceFileNameArgs, description="Delete a named file from the current conversation workspace.")
def file_delete(file_name: str) -> ToolResult:
    target = _safe_file_name(file_name)
    if not target.is_file():
        raise ValueError(f"Workspace file does not exist: '{file_name}'.")
    target.unlink()
    return _result(target, "deleted")


@tool(
    TOOL_NAME_FILE_PROMOTE,
    args_schema=WorkspacePromoteArgs,
    description="Promote completed workspace files into the user's managed files area and return downloadable evidence.",
)
def file_promote(file_names: list[str]) -> ToolResult:
    sources = [_safe_file_name(file_name) for file_name in file_names]
    for file_name, source in zip(file_names, sources):
        if not source.is_file():
            raise ValueError(f"Workspace file does not exist: '{file_name}'.")

    active_state = current_agent_state.get()
    user_id = active_state.execution_context.user_profile.user_id if active_state is not None else None
    managed_paths = [scoped_file_path(source.name, user_id=user_id) for source in sources]
    duplicate_names = {path.name for path in managed_paths if managed_paths.count(path) > 1}
    if duplicate_names:
        raise ValueError(f"Multiple workspace files resolve to the same managed filename: {', '.join(sorted(duplicate_names))}.")

    repository = AssetRepository()
    files = []
    evidence = []
    for source, managed_path in zip(sources, managed_paths):
        managed_path.parent.mkdir(parents=True, exist_ok=True)
        existing_file = next(
            (
                file
                for file in repository.list_files(
                    user_id=user_id,
                    query=managed_path.name,
                    origin=AssetOrigin.GENERATED,
                )
                if file.name == managed_path.name
            ),
            None,
        )
        shutil.copy2(source, managed_path)
        file = repository.create_file(
            asset_id=existing_file.id if existing_file else None,
            name=managed_path.name,
            storage_path=managed_path.as_posix(),
            mime_type=mimetypes.guess_type(managed_path.name)[0] or "application/octet-stream",
            user_id=user_id,
            origin=AssetOrigin.GENERATED,
            size_bytes=managed_path.stat().st_size,
        )
        files.append(file)
        file_url = static_file_url(file.storage_path)
        evidence.append(EvidenceView(
            summary="Workspace file copied to managed files and is available for download.",
            source=TOOL_NAME_FILE_PROMOTE,
        type="file",
        metadata={
                "file_id": str(file.id),
                "filename": file.name,
                "mime_type": file.mime_type,
                "storage_path": file.storage_path,
            },
        data={
            "item_id": str(file.id),
            "title": file.name,
            "urls": [{"url": file_url}] if file_url else [],
        }))
    return ToolResult(
        result=FileListResult(files=files),
        evidence=evidence,
    )


__all__ = [
    "file_write",
    "file_read",
    "file_edit",
    "file_search",
    "file_delete",
    "file_promote",
]

