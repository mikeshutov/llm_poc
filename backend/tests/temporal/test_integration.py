import asyncio
from dataclasses import replace
import os
import signal
from uuid import uuid4

import pytest
from temporalio.client import Client
from temporalio.worker import Replayer

from temporal.configs.settings import load_settings
from temporal.examples.smoke.activities import SmokeActivities
from temporal.examples.smoke.models import SmokeRequest
from temporal.examples.smoke.workflow import SmokeWorkflow
from temporal.primitives.worker import run_worker


pytestmark = pytest.mark.skipif(
    os.getenv("TEMPORAL_INTEGRATION_TESTS") != "1",
    reason="Run explicitly with TEMPORAL_INTEGRATION_TESTS=1 and a running Temporal stack",
)


def test_real_workflow_database_check_and_history_replay():
    async def verify():
        settings = load_settings()
        client = await Client.connect(settings.address, namespace=settings.namespace)
        handle = await client.start_workflow(
            SmokeWorkflow.run, SmokeRequest("integration test"),
            id=f"smoke-integration-{uuid4().hex}", task_queue=settings.task_queue,
        )
        result = await asyncio.wait_for(handle.result(), timeout=90)
        assert result.message == "integration test"
        assert result.database
        history = await handle.fetch_history()
        await Replayer(workflows=[SmokeWorkflow]).replay_workflow(history)

    asyncio.run(asyncio.wait_for(verify(), timeout=120))


def test_local_worker_executes_and_shuts_down_cleanly():
    async def verify():
        settings = replace(load_settings(), task_queue=f"smoke-local-{uuid4().hex}")
        activities = SmokeActivities(settings.database_url)
        task = asyncio.create_task(run_worker(
            settings, workflows=[SmokeWorkflow], activities=[activities.check_application_database],
        ))
        try:
            client = await Client.connect(settings.address, namespace=settings.namespace)
            handle = await client.start_workflow(
                SmokeWorkflow.run, SmokeRequest("local worker"),
                id=f"smoke-local-{uuid4().hex}", task_queue=settings.task_queue,
            )
            result = await asyncio.wait_for(handle.result(), timeout=60)
            assert result.message == "local worker"
            assert result.database
        finally:
            if not task.done():
                handler = signal.getsignal(signal.SIGTERM)
                if callable(handler):
                    handler(signal.SIGTERM, None)
                else:
                    task.cancel()
            await asyncio.wait_for(task, timeout=35)

    asyncio.run(asyncio.wait_for(verify(), timeout=100))
