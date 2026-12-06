from types import SimpleNamespace

from capabilities.adapters.code.execution import _run_python_in_docker
from common.config import UTF8_ENCODING


def test_code_execution_uses_restricted_docker_invocation(monkeypatch) -> None:
    captured = {"commands": [], "kwargs": []}

    def fake_run(command, **kwargs):
        captured["commands"].append(command)
        captured["kwargs"].append(kwargs)
        if command[1] == "start":
            return SimpleNamespace(stdout="4\n", stderr="", returncode=0)
        return SimpleNamespace(stdout="4\n", stderr="", returncode=0)

    monkeypatch.setattr("capabilities.adapters.code.execution.subprocess.run", fake_run)
    monkeypatch.setattr("capabilities.adapters.code.execution._copy_workspace_from_container", lambda *_args: "")

    result = _run_python_in_docker("print(2 + 2)", timeout_seconds=7)

    command = next(command for command in captured["commands"] if command[1] == "create")
    assert result.stdout == "4\n"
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
