"""Worker entrypoints remain importable without any UI runtime."""

import importlib


def test_temporal_runner_imports_without_ui_dependencies():
    module = importlib.import_module("agent_runtime.temporal_agent_runner")
    assert module is not None
