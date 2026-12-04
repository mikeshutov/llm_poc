from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy

from agent_runtime.temporal.models import AgentRequestInput, AgentRequestReference


@workflow.defn
class AgentRequestWorkflow:
    @workflow.run
    async def run(self, request: AgentRequestInput) -> AgentRequestReference:
        # The whole request is not idempotent; do not retry its tool side effects.
        return await workflow.execute_activity(
            "run_agent_request",
            request,
            result_type=AgentRequestReference,
            start_to_close_timeout=timedelta(minutes=30),
            retry_policy=RetryPolicy(maximum_attempts=1),
        )
