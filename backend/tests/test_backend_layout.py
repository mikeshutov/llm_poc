from pathlib import Path
import os
import runpy
from types import SimpleNamespace

from fastapi.testclient import TestClient

from api.server import app
from db.constants import MIGRATIONS_DIR


ROOT = Path(__file__).resolve().parents[2]


def test_migrations_are_found_independently_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert MIGRATIONS_DIR == ROOT / "backend" / "db" / "migrations"
    assert (MIGRATIONS_DIR / "000_initial_schema.sql").is_file()
    assert (MIGRATIONS_DIR / "034_checkpoint_evidence_visibility.sql").is_file()


def test_backend_api_serves_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_development_launcher_runs_backend_entrypoints_from_repository_root(monkeypatch):
    launcher = runpy.run_path(str(ROOT / "scripts" / "start.py"))
    calls = []

    def start(command, *, cwd, env):
        calls.append((command, cwd, env))
        return SimpleNamespace(wait=lambda: 0, poll=lambda: 0)

    monkeypatch.delenv("API_SERVER_URL", raising=False)
    monkeypatch.setattr(launcher["subprocess"], "Popen", start)

    assert launcher["main"]() == 0
    api_command, frontend_command = (call[0] for call in calls)
    assert "api.server:app" in api_command
    assert api_command[api_command.index("--app-dir") + 1] == str(ROOT / "backend")
    assert frontend_command[:3] == ["npm.cmd" if os.name == "nt" else "npm", "run", "dev"]
    assert calls[0][1] == ROOT
    assert calls[1][1] == ROOT / "frontend"
    assert all(env["API_SERVER_URL"] == "http://localhost:8090" for _, _, env in calls)
