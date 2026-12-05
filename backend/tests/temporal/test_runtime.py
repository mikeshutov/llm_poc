import argparse
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from temporalio.testing import ActivityEnvironment

from temporal.configs import settings as config
from temporal.examples.smoke import activities, client as smoke, workflow as workflows
from temporal.examples.smoke.models import SmokeRequest, SmokeResult
from temporal.primitives import health, worker
from agent_runtime import temporal_agent_runner as runner
from agent_runtime.temporal.activities.agent_request import run_agent_request
from agent_runtime.temporal.workflows.agent_request import AgentRequestWorkflow


@pytest.fixture
def settings():
    return config.TemporalSettings("localhost:7233", "test", "test-queue", "postgresql://test", "test-worker")


def test_settings_defaults_and_environment(monkeypatch):
    dotenv = MagicMock()
    monkeypatch.setattr(config, "load_dotenv", dotenv)
    for name in ("TEMPORAL_ADDRESS", "TEMPORAL_NAMESPACE", "TEMPORAL_TASK_QUEUE", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    defaults = config.load_settings()
    dotenv.assert_called_once_with(Path(__file__).resolve().parents[3] / ".env", override=False)
    assert defaults.address == "localhost:7233"
    assert defaults.namespace == "llm-poc"
    assert defaults.task_queue == "agent-runtime"
    assert defaults.database_url.endswith("@localhost:5432/products")
    monkeypatch.setenv("TEMPORAL_ADDRESS", "temporal:7233")
    monkeypatch.setenv("DATABASE_URL", "postgresql://app:app@db:5432/products")
    configured = config.load_settings()
    assert configured.address == "temporal:7233"
    assert "@db:5432/" in configured.database_url


def test_runner_registers_concrete_jobs(settings, monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(runner, "run_worker", run)
    monkeypatch.setattr(runner, "load_settings", lambda: settings)

    runner.main()

    assert run.await_count == 1
    assert run.call_args.args == (settings,)
    assert run.call_args.kwargs["workflows"] == [workflows.SmokeWorkflow, AgentRequestWorkflow]
    registered = run.call_args.kwargs["activities"]
    assert len(registered) == 2
    assert registered[0].__self__.database_url == settings.database_url
    assert registered[1] is run_agent_request


def test_activity_checks_application_database_read_only(database_connection_factory, monkeypatch):
    connection, cursor = database_connection_factory(row=("products", 1))
    connect = MagicMock(return_value=connection)
    connection.__enter__.return_value = connection
    monkeypatch.setattr(activities.psycopg, "connect", connect)

    result = ActivityEnvironment().run(activities.SmokeActivities("postgresql://test").check_application_database, "ok")

    assert result == SmokeResult("ok", "products")
    cursor.execute.assert_called_once_with("SELECT current_database(), 1")
    assert "default_transaction_read_only=on" in connect.call_args.kwargs["options"]
    assert connect.call_args.kwargs["connect_timeout"] == 5


def test_activity_propagates_database_failure(monkeypatch):
    monkeypatch.setattr(activities.psycopg, "connect", MagicMock(side_effect=RuntimeError("DB unavailable")))
    with pytest.raises(RuntimeError, match="DB unavailable"):
        ActivityEnvironment().run(activities.SmokeActivities("postgresql://test").check_application_database, "ok")


@pytest.mark.parametrize("delay", [0, 3])
def test_workflow_uses_durable_timer_and_bounded_activity(monkeypatch, delay):
    execute = AsyncMock(return_value=SmokeResult("ok", "products"))
    sleep = AsyncMock()
    monkeypatch.setattr(workflows.workflow, "execute_activity", execute)
    monkeypatch.setattr(workflows.workflow, "sleep", sleep)

    result = asyncio.run(workflows.SmokeWorkflow().run(SmokeRequest("ok", delay)))

    assert result == SmokeResult("ok", "products")
    if delay:
        sleep.assert_awaited_once_with(delay)
    else:
        sleep.assert_not_awaited()
    assert execute.call_args.args == ("check_application_database", "ok")
    assert execute.call_args.kwargs["retry_policy"].maximum_attempts == 3
    assert execute.call_args.kwargs["start_to_close_timeout"] == timedelta(seconds=30)


def test_worker_registration_and_graceful_shutdown(settings, monkeypatch):
    handlers = {}
    restored = []

    def signal_handler(signum, handler):
        if callable(handler):
            handlers[signum] = handler
        else:
            restored.append(signum)
        return 0

    registered = {}

    class FakeWorker:
        def __init__(self, client, **kwargs):
            registered.update(kwargs)

        async def __aenter__(self):
            handlers[worker.signal.SIGTERM](None, None)
            return self

        async def __aexit__(self, *args):
            registered["shutdown"] = True

    monkeypatch.setattr(worker.Client, "connect", AsyncMock())
    monkeypatch.setattr(worker, "Worker", FakeWorker)
    monkeypatch.setattr(worker.signal, "signal", signal_handler)
    activity = lambda: None
    asyncio.run(worker.run_worker(settings, workflows=[workflows.SmokeWorkflow], activities=[activity]))

    assert registered["workflows"] == [workflows.SmokeWorkflow]
    assert registered["activities"] == [activity]
    assert registered["task_queue"] == settings.task_queue
    assert registered["graceful_shutdown_timeout"] == timedelta(seconds=30)
    assert registered["shutdown"]
    assert len(restored) == 2


@pytest.mark.parametrize("identity,age,healthy", [("test-worker", 0, True), ("other-worker", 0, False), ("test-worker", 120, False)])
def test_health_requires_this_worker_to_be_polling(settings, monkeypatch, identity, age, healthy):
    accessed = datetime.now(timezone.utc) - timedelta(seconds=age)
    poller = SimpleNamespace(identity=identity, last_access_time=SimpleNamespace(ToDatetime=lambda **kwargs: accessed))
    client = SimpleNamespace(workflow_service=SimpleNamespace(
        describe_task_queue=AsyncMock(return_value=SimpleNamespace(pollers=[poller])),
    ))
    monkeypatch.setattr(health.Client, "connect", AsyncMock(return_value=client))
    if healthy:
        asyncio.run(health.check_worker(settings))
    else:
        with pytest.raises(RuntimeError, match="not polling"):
            asyncio.run(health.check_worker(settings))


def test_smoke_client_starts_workflow_and_prints_result(settings, monkeypatch, capsys):
    handle = SimpleNamespace(id="smoke-test", first_execution_run_id="run-test", result=AsyncMock(return_value=SmokeResult("ok", "products")))
    client = SimpleNamespace(
        start_workflow=AsyncMock(return_value=handle),
        wait_for_workflow=AsyncMock(return_value=SmokeResult("ok", "products")),
    )
    monkeypatch.setattr(smoke.TemporalClient, "connect", AsyncMock(return_value=client))
    args = argparse.Namespace(message="ok", delay_seconds=0, workflow_id="smoke-test", wait_timeout=10)

    asyncio.run(smoke.run_smoke(args))

    assert client.start_workflow.call_args.kwargs["workflow_id"] == "smoke-test"
    client.wait_for_workflow.assert_awaited_once_with(handle)
    assert '"run_id": "run-test"' in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [["--delay-seconds", "-1"], ["--delay-seconds", "nan"], ["--wait-timeout", "0"]])
def test_smoke_cli_rejects_invalid_timeouts(monkeypatch, arguments):
    monkeypatch.setattr("sys.argv", ["smoke", *arguments])
    with pytest.raises(SystemExit) as error:
        smoke.main()
    assert error.value.code == 2
