import logging

import psycopg
from temporalio import activity

from temporal.examples.smoke.models import SmokeResult


logger = logging.getLogger(__name__)


class SmokeActivities:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    @activity.defn(name="check_application_database")
    def check_application_database(self, message: str) -> SmokeResult:
        info = activity.info()
        logger.info("Checking application DB workflow=%s run=%s activity=%s attempt=%s",
                    info.workflow_id, info.workflow_run_id, info.activity_id, info.attempt)
        with psycopg.connect(
            self.database_url,
            connect_timeout=5,
            options="-c default_transaction_read_only=on -c statement_timeout=5000",
        ) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT current_database(), 1")
                database, value = cursor.fetchone()
        if value != 1:
            raise RuntimeError("Application database connectivity check failed")
        return SmokeResult(message=message, database=database)
