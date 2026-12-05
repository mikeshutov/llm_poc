from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import asyncio

from temporal.client import TemporalClient
from temporal.configs import settings as config


def test_connect_loads_settings_and_connects(monkeypatch):
    settings = config.TemporalSettings("localhost:7233", "test", "test-queue", "postgresql://test", "test-worker")
    raw_client = object()
    connect = AsyncMock(return_value=raw_client)
    monkeypatch.setattr("temporal.client.load_settings", lambda: settings)
    monkeypatch.setattr("temporal.client.Client.connect", connect)

    client = asyncio.run(TemporalClient.connect())

    assert client.task_queue == "test-queue"
    assert client._client is raw_client
    connect.assert_awaited_once_with("localhost:7233", namespace="test")


def test_start_and_execute_workflows_use_default_task_queue():
    handle = SimpleNamespace(result=AsyncMock(return_value="result"))
    raw_client = MagicMock()
    raw_client.start_workflow = AsyncMock(return_value=handle)
    client = TemporalClient(raw_client, task_queue="default-queue")

    result = asyncio.run(client.execute_workflow("Workflow.run", "payload", workflow_id="workflow-id"))

    assert result == "result"
    raw_client.start_workflow.assert_awaited_once_with(
        "Workflow.run",
        "payload",
        id="workflow-id",
        task_queue="default-queue",
    )
    handle.result.assert_awaited_once_with()


def test_lifecycle_methods_delegate_to_workflow_handle():
    handle = SimpleNamespace(
        cancel=AsyncMock(),
        terminate=AsyncMock(),
        signal=AsyncMock(),
        query=AsyncMock(return_value="query-result"),
    )
    raw_client = MagicMock()
    raw_client.get_workflow_handle.return_value = handle
    client = TemporalClient(raw_client, task_queue="queue")

    async def exercise():
        await client.cancel_workflow("workflow-id", reason="stop")
        await client.terminate_workflow("workflow-id", run_id="run-id", reason="end")
        await client.signal_workflow("workflow-id", "update", {"value": 1}, run_id="run-id")
        return await client.query_workflow("workflow-id", "status", run_id="run-id")

    assert asyncio.run(exercise()) == "query-result"
    assert raw_client.get_workflow_handle.call_count == 4
    handle.cancel.assert_awaited_once_with(reason="stop")
    handle.terminate.assert_awaited_once_with(reason="end")
    handle.signal.assert_awaited_once_with("update", {"value": 1})
    handle.query.assert_awaited_once_with("status")
