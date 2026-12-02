import pytest

@pytest.fixture
def runtime_workspace(tmp_path, monkeypatch):
    """Route runtime file operations to one isolated workspace."""
    monkeypatch.setattr("assets.files.storage.conversation_workspace_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr("capabilities.adapters.workspace.files.conversation_workspace_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr("capabilities.adapters.workspace.files._workspace_root", lambda: tmp_path)
    return tmp_path
