import io
import tarfile
from types import SimpleNamespace

from capabilities.tools.code.models import CodeExecuteArgs, CodeInputFile
from capabilities.tools.code.sandbox import SandboxCodeExecutor
from common.config import UTF8_ENCODING


def test_code_execution_uses_restricted_docker_invocation(monkeypatch) -> None:
    captured = {"commands": [], "kwargs": []}

    def fake_run(command, **kwargs):
        captured["commands"].append(command)
        captured["kwargs"].append(kwargs)
        if command[1] == "start":
            return SimpleNamespace(stdout="4\n", stderr="", returncode=0)
        return SimpleNamespace(stdout="4\n", stderr="", returncode=0)

    monkeypatch.setattr("capabilities.tools.code.execution.subprocess.run", fake_run)
    monkeypatch.setattr(SandboxCodeExecutor, "copy_from_container", lambda *_args: ("", []))

    result = SandboxCodeExecutor().execute("print(2 + 2)", timeout_seconds=7)

    command = next(command for command in captured["commands"] if command[1] == "create")
    assert result.message == "Code execution completed. Read the generated workspace files for the results."
    assert "--network" in command and command[command.index("--network") + 1] == "none"
    assert "--read-only" in command
    assert "--cap-drop" in command and command[command.index("--cap-drop") + 1] == "ALL"
    assert "--memory" in command and command[command.index("--memory") + 1] == "128m"
    assert "--cpus" in command and command[command.index("--cpus") + 1] == "0.5"
    exec_index = next(index for index, command in enumerate(captured["commands"]) if command[1] == "exec")
    assert captured["kwargs"][exec_index]["timeout"] == 7
    assert captured["kwargs"][exec_index]["check"] is False
    assert captured["kwargs"][exec_index]["encoding"] == UTF8_ENCODING
    assert captured["kwargs"][exec_index]["errors"] == "replace"


def test_selected_workspace_files_are_archived_for_sandbox_input(tmp_path, monkeypatch) -> None:
    source = tmp_path / "data.csv"
    source.write_bytes(b"value\n4\n")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        return SimpleNamespace(stdout=b"", stderr=b"", returncode=0)

    monkeypatch.setattr("capabilities.tools.code.execution.subprocess.run", fake_run)

    assert SandboxCodeExecutor().copy_into_container("sandbox", [(source, "data.csv")]) == ""
    assert captured["command"] == [
        "docker", "exec", "--interactive", "sandbox", "tar", "-C", "/workspace", "-xf", "-"
    ]
    with tarfile.open(fileobj=io.BytesIO(captured["kwargs"]["input"]), mode="r:") as archive:
        assert archive.getnames() == ["data.csv"]
        assert archive.extractfile("data.csv").read() == b"value\n4\n"


def test_code_execute_args_expose_explicit_input_file_selection() -> None:
    args = CodeExecuteArgs(
        code="print(1)",
        input_files=[CodeInputFile(name="data.csv", type="workspace")],
    )

    assert args.input_files[0].name == "data.csv"
    assert args.input_files[0].type == "workspace"
