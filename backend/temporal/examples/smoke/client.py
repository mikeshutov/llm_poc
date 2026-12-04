import argparse
import asyncio
from dataclasses import asdict
from datetime import timedelta
import json
import math
import sys
from uuid import uuid4

from temporalio.client import Client

from temporal.configs.settings import load_settings
from temporal.examples.smoke.models import SmokeRequest
from temporal.examples.smoke.workflow import SmokeWorkflow


async def run_smoke(args: argparse.Namespace) -> None:
    settings = load_settings()
    client = await Client.connect(settings.address, namespace=settings.namespace)
    handle = await client.start_workflow(
        SmokeWorkflow.run,
        SmokeRequest(message=args.message, delay_seconds=args.delay_seconds),
        id=args.workflow_id or f"smoke-{uuid4().hex}",
        task_queue=settings.task_queue,
        execution_timeout=timedelta(seconds=args.delay_seconds + 120),
    )
    print(json.dumps({"workflow_id": handle.id, "run_id": handle.first_execution_run_id}), flush=True)
    result = await asyncio.wait_for(handle.result(), timeout=args.wait_timeout)
    print(json.dumps(asdict(result)), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Temporal/application-DB smoke workflow")
    parser.add_argument("--message", default="Temporal smoke test completed")
    parser.add_argument("--workflow-id")
    parser.add_argument("--delay-seconds", type=float, default=0)
    parser.add_argument("--wait-timeout", type=float, default=180)
    args = parser.parse_args()
    if not math.isfinite(args.delay_seconds) or args.delay_seconds < 0:
        parser.error("--delay-seconds must be finite and nonnegative")
    if not math.isfinite(args.wait_timeout) or args.wait_timeout <= 0:
        parser.error("--wait-timeout must be finite and positive")
    try:
        # Includes connection/start time; result waiting is also explicitly bounded.
        asyncio.run(asyncio.wait_for(run_smoke(args), timeout=args.wait_timeout + 15))
    except TimeoutError:
        print("Smoke client timed out. An already submitted workflow continues; inspect Temporal UI.", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Smoke workflow failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
