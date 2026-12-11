from __future__ import annotations

import io
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path
from uuid import uuid4

from common.config import UTF8_ENCODING
from capabilities.tools.code.models import CodeExecutionResult


DEFAULT_IMAGE = "python:3.12-slim"
class SandboxCodeExecutor:
    """Run Python code in a restricted, disposable Docker container."""

    def __init__(self, image: str | None = None) -> None:
        self.image = image or os.getenv("CODE_EXECUTION_DOCKER_IMAGE", DEFAULT_IMAGE).strip() or DEFAULT_IMAGE

    def copy_from_container(self, container_name: str, destination: Path) -> tuple[str, list[str]]:
        archived = subprocess.run(
            ["docker", "exec", container_name, "tar", "-C", "/workspace", "-cf", "-", "."],
            capture_output=True,
            timeout=30,
            check=False,
        )
        if archived.returncode != 0:
            return archived.stderr.decode(UTF8_ENCODING, errors="replace"), []
        destination.mkdir(parents=True, exist_ok=True)
        copied_files: list[str] = []
        try:
            with tarfile.open(fileobj=io.BytesIO(archived.stdout), mode="r:") as archive:
                for member in archive.getmembers():
                    if not member.isfile():
                        continue
                    target = (destination / member.name).resolve()
                    target.relative_to(destination.resolve())
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = archive.extractfile(member)
                    if source is not None:
                        target.write_bytes(source.read())
                        copied_files.append(target.relative_to(destination.resolve()).as_posix())
        except (OSError, tarfile.TarError, ValueError) as exc:
            return str(exc), copied_files
        return "", copied_files

    def copy_into_container(self, container_name: str, selected_files: list[tuple[Path, str]]) -> str:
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
        return copied.stderr.decode(UTF8_ENCODING, errors="replace") if copied.returncode else ""

    def execute(
        self,
        code: str,
        timeout_seconds: int,
        workspace_path: Path,
        selected_files: list[tuple[Path, str]],
    ) -> CodeExecutionResult:
        container_name = f"code-execution-{uuid4().hex}"
        with tempfile.TemporaryDirectory(prefix="code-execution-") as sandbox:
            execution_workspace = workspace_path or Path(sandbox)
            create_command = [
                "docker", "create", "--name", container_name, "--network", "none", "--read-only",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m", "--tmpfs", "/workspace:rw,nosuid,nodev,size=64m,mode=1777",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "64",
                "--memory", "128m", "--cpus", "0.5", "--user", "65532:65532", "--workdir", "/workspace",
                self.image, "sleep", "3600",
            ]
            command_kwargs = {"capture_output": True, "text": True, "encoding": UTF8_ENCODING, "errors": "replace", "check": False}
            created = False
            try:
                created_result = subprocess.run(create_command, **command_kwargs)
                if created_result.returncode:
                    return CodeExecutionResult(exit_code=created_result.returncode, error="Unable to create the code sandbox.")
                created = True
                started = subprocess.run(["docker", "start", container_name], **command_kwargs)
                if started.returncode:
                    return CodeExecutionResult(exit_code=started.returncode, error="Unable to start the code sandbox.")
                input_error = self.copy_into_container(container_name, selected_files)
                if input_error:
                    return CodeExecutionResult(error="Unable to prepare selected workspace files.")
                try:
                    completed = subprocess.run(["docker", "exec", "--interactive", container_name, "python", "-I", "-S", "-"], input=code, timeout=timeout_seconds, **command_kwargs)
                except subprocess.TimeoutExpired as exc:
                    subprocess.run(["docker", "kill", container_name], **command_kwargs)
                    return CodeExecutionResult(timed_out=True, error=f"Code execution exceeded the {timeout_seconds}-second timeout.")
                workspace_error, files = self.copy_from_container(container_name, execution_workspace)
                if workspace_error:
                    return CodeExecutionResult(exit_code=completed.returncode, files=files, error="Unable to collect code execution files.")
                return CodeExecutionResult(
                    message="Code execution completed. Read the generated workspace files for the results.",
                    files=files,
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
