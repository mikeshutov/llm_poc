from typing import Any

from temporalio.client import Client

from temporal.configs.settings import load_settings


class TemporalClient:
    """Reusable application client for starting and controlling Temporal jobs."""

    def __init__(self, client: Client, *, task_queue: str):
        self._client = client
        self.task_queue = task_queue

    @classmethod
    async def connect(cls) -> "TemporalClient":
        settings = load_settings()
        client = await Client.connect(settings.address, namespace=settings.namespace)
        return cls(client, task_queue=settings.task_queue)

    async def start_workflow(
        self,
        workflow: Any,
        *args: Any,
        workflow_id: str,
        task_queue: str | None = None,
        **kwargs: Any,
    ) -> Any:
        return await self._client.start_workflow(
            workflow,
            *args,
            id=workflow_id,
            task_queue=task_queue or self.task_queue,
            **kwargs,
        )

    async def wait_for_workflow(self, handle: Any) -> Any:
        return await handle.result()

    async def execute_workflow(
        self,
        workflow: Any,
        *args: Any,
        workflow_id: str,
        task_queue: str | None = None,
        **kwargs: Any,
    ) -> Any:
        handle = await self.start_workflow(
            workflow,
            *args,
            workflow_id=workflow_id,
            task_queue=task_queue,
            **kwargs,
        )
        return await self.wait_for_workflow(handle)

    def get_workflow_handle(self, workflow_id: str, *, run_id: str | None = None) -> Any:
        return self._client.get_workflow_handle(workflow_id, run_id=run_id)

    async def cancel_workflow(
        self,
        workflow_id: str,
        *,
        run_id: str | None = None,
        reason: str = "Cancelled by client",
    ) -> None:
        await self.get_workflow_handle(workflow_id, run_id=run_id).cancel(reason=reason)

    async def terminate_workflow(
        self,
        workflow_id: str,
        *,
        run_id: str | None = None,
        reason: str = "Terminated by client",
    ) -> None:
        await self.get_workflow_handle(workflow_id, run_id=run_id).terminate(reason=reason)

    async def signal_workflow(
        self,
        workflow_id: str,
        signal_name: str,
        *args: Any,
        run_id: str | None = None,
    ) -> None:
        await self.get_workflow_handle(workflow_id, run_id=run_id).signal(signal_name, *args)

    async def query_workflow(
        self,
        workflow_id: str,
        query_name: str,
        *args: Any,
        run_id: str | None = None,
    ) -> Any:
        return await self.get_workflow_handle(workflow_id, run_id=run_id).query(query_name, *args)
