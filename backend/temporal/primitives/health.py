import asyncio
from datetime import datetime, timezone

from temporalio.api.enums.v1 import TaskQueueType
from temporalio.api.taskqueue.v1 import TaskQueue
from temporalio.api.workflowservice.v1 import DescribeTaskQueueRequest
from temporalio.client import Client

from temporal.configs.settings import load_settings, TemporalSettings


async def check_worker(settings: TemporalSettings) -> None:
    client = await Client.connect(settings.address, namespace=settings.namespace)
    response = await client.workflow_service.describe_task_queue(DescribeTaskQueueRequest(
        namespace=settings.namespace,
        task_queue=TaskQueue(name=settings.task_queue),
        task_queue_type=TaskQueueType.TASK_QUEUE_TYPE_WORKFLOW,
    ))
    now = datetime.now(timezone.utc)
    if not any(
        poller.identity == settings.identity
        and (now - poller.last_access_time.ToDatetime(tzinfo=timezone.utc)).total_seconds() < 60
        for poller in response.pollers
    ):
        raise RuntimeError("This worker is not polling its task queue")


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(check_worker(load_settings()), timeout=8))
