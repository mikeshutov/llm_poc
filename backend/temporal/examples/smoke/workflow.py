from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

from temporal.examples.smoke.models import SmokeRequest, SmokeResult


@workflow.defn
class SmokeWorkflow:
    @workflow.run
    async def run(self, request: SmokeRequest) -> SmokeResult:
        if request.delay_seconds:
            await workflow.sleep(request.delay_seconds)
        return await workflow.execute_activity(
            "check_application_database",
            request.message,
            result_type=SmokeResult,
            start_to_close_timeout=timedelta(seconds=30),
            schedule_to_close_timeout=timedelta(seconds=60),
            retry_policy=RetryPolicy(
                initial_interval=timedelta(seconds=1),
                maximum_interval=timedelta(seconds=5),
                maximum_attempts=3,
            ),
        )
