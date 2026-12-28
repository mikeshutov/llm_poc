"""Worker entrypoints remain importable without any UI runtime."""

import importlib

from agent_runtime.service import _build_task_with_attachments


def test_temporal_runner_imports_without_ui_dependencies():
    module = importlib.import_module("agent_runtime.temporal_agent_runner")
    assert module is not None


def test_build_task_with_attachments_is_conditional() -> None:
    assert _build_task_with_attachments("Summarize this", None) == "Summarize this"
    assert _build_task_with_attachments("Summarize this", {"attachments": []}) == "Summarize this"


def test_build_task_with_attachments_includes_filename_and_asset_id() -> None:
    result = _build_task_with_attachments(
        "Summarize this",
        {"attachments": [{"filename": "report.pdf", "asset_id": "asset-123"}]},
    )

    assert result == "Summarize this\n\nAttached files:\n- report.pdf (asset_id: asset-123)"
