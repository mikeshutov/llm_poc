import asyncio
import logging

from temporal.configs.settings import load_settings
from temporal.examples.smoke.activities import SmokeActivities
from temporal.examples.smoke.workflow import SmokeWorkflow
from temporal.primitives.worker import run_worker


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = load_settings()
    activities = SmokeActivities(settings.database_url)
    asyncio.run(run_worker(
        settings,
        workflows=[SmokeWorkflow],
        activities=[activities.check_application_database],
    ))


if __name__ == "__main__":
    main()
