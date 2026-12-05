"""Worker imports must not require the Streamlit UI runtime."""

import importlib


def test_temporal_runner_import_does_not_require_streamlit(monkeypatch):
    real_import = __import__

    def import_without_streamlit(name, *args, **kwargs):
        if name == "streamlit" or name.startswith("streamlit."):
            raise ModuleNotFoundError("No module named 'streamlit'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", import_without_streamlit)
    importlib.import_module("agent_runtime.temporal_agent_runner")
