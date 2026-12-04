import ast
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]


def test_temporal_services_have_ordered_setup_and_isolated_databases():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    assert services["temporal"]["depends_on"]["temporal-schema-setup"]["condition"] == "service_completed_successfully"
    assert services["temporal-agent-runner"]["depends_on"]["temporal-namespace-setup"]["condition"] == "service_completed_successfully"
    assert services["temporal-db-setup"]["environment"]["PGDATABASE"] == "postgres"
    assert services["temporal"]["environment"]["POSTGRES_USER"] == "temporal"
    assert services["temporal"]["environment"]["NUM_HISTORY_SHARDS"] == "512"
    assert services["temporal"]["environment"]["DYNAMIC_CONFIG_FILE_PATH"] == "/etc/temporal/dynamicconfig.yaml"
    assert "./services/temporal/dynamicconfig.yaml:/etc/temporal/dynamicconfig.yaml:ro" in services["temporal"]["volumes"]
    assert yaml.safe_load((ROOT / "services/temporal/dynamicconfig.yaml").read_text()) == {}
    assert services["temporal"]["image"] == "temporalio/server:1.32.2"
    assert services["temporal-schema-setup"]["image"] == "temporalio/admin-tools:1.32.2"
    assert services["temporal-ui"]["image"] == "temporalio/ui:2.56.1"
    for name in ("temporal", "temporal-ui"):
        assert all(port.startswith("127.0.0.1:") for port in services[name]["ports"])
    assert "profiles" not in services["temporal-agent-runner"]
    assert "@db:5432/products" in services["temporal-agent-runner"]["environment"]["DATABASE_URL"]
    assert services["temporal-agent-runner"]["healthcheck"]["test"][-1] == "temporal.primitives.health"
    dockerfile = (ROOT / "services/temporal/Dockerfile").read_text()
    assert '"agent_runtime.temporal_agent_runner"' in dockerfile


def test_shared_temporal_package_does_not_depend_on_agent_runtime():
    for path in (ROOT / "backend/temporal").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("agent_runtime"), path
            elif isinstance(node, ast.Import):
                assert all(not alias.name.startswith("agent_runtime") for alias in node.names), path


def test_setup_scripts_are_lf_and_never_reset_schema():
    for path in (ROOT / "services" / "temporal").glob("*.sh"):
        content = path.read_bytes()
        assert b"\r" not in content
        assert b"set -eu" in content
        assert b"DROP " not in content
        assert b"--overwrite" not in content
