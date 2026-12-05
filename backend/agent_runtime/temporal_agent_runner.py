import asyncio
import logging

from temporal.configs.settings import load_settings
from temporal.examples.smoke.activities import SmokeActivities
from temporal.examples.smoke.workflow import SmokeWorkflow
from temporal.primitives.worker import run_worker
from agent_runtime.temporal.activities.agent_request import run_agent_request
from agent_runtime.temporal.workflows.agent_request import AgentRequestWorkflow


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = load_settings()
    activities = SmokeActivities(settings.database_url)
    asyncio.run(run_worker(
        settings,
        workflows=[SmokeWorkflow, AgentRequestWorkflow],
        activities=[activities.check_application_database, run_agent_request],
    ))


if __name__ == "__main__":
    main()
