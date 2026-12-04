import asyncio
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import logging
import signal

from temporalio.client import Client
from temporalio.worker import Worker

from temporal.configs.settings import TemporalSettings


logger = logging.getLogger(__name__)


async def run_worker(
    settings: TemporalSettings,
    *,
    workflows: Sequence[type],
    activities: Sequence[Callable],
) -> None:
    client = await Client.connect(settings.address, namespace=settings.namespace, identity=settings.identity)
    stopping = asyncio.Event()
    loop = asyncio.get_running_loop()
    previous_handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(
            signum, lambda *_: loop.call_soon_threadsafe(stopping.set),
        )
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            async with Worker(
                client,
                task_queue=settings.task_queue,
                workflows=workflows,
                activities=activities,
                activity_executor=executor,
                graceful_shutdown_timeout=timedelta(seconds=30),
            ):
                logger.info("Worker polling address=%s namespace=%s queue=%s identity=%s",
                            settings.address, settings.namespace, settings.task_queue, settings.identity)
                await stopping.wait()
                logger.info("Worker shutting down")
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


