# Temporal foundation

Temporal is included in the default Docker Compose stack. It currently runs only
a smoke workflow; application requests and agents still use the existing executor.
It does not persist or share the in-memory `AgentState` yet.

## Start

From the repository root:

```text
docker compose up -d --build
```

To start just Temporal and its dependencies without rebuilding the model services:

```text
docker compose up -d --build temporal-agent-runner temporal-ui
docker compose exec temporal-agent-runner python -m temporal.examples.smoke.client
```

Open the UI at <http://localhost:8080> and select the `llm-poc` namespace.
The server is reachable at `localhost:7233`. Both host ports bind to localhost;
this local setup has no TLS or authentication and is not a production deployment.

The startup chain is PostgreSQL health, database/role provisioning, schema setup,
Temporal Server health, namespace creation, and agent-runner startup. One-shot
setup containers normally exit successfully; they are not long-running services.
The runner health check verifies that this worker identity is polling its queue.

## Persistence and credentials

The existing `pgdata` volume is preserved. `temporal-db-setup` creates a dedicated
`temporal` login and databases `temporal` and `temporal_visibility`. These are
separate from the application database `products`. Setup supports existing volumes
and repeated runs; it never drops tables, takes ownership of existing databases,
or silently changes existing passwords. Set `TEMPORAL_DB_PASSWORD` before first
startup (local default: `temporal`); changing it later requires an explicit role
password rotation in PostgreSQL. Temporal schemas are managed by the pinned
Temporal tools, not the application's migration runner.

The agent runner separately receives the application's `DATABASE_URL`, defaulting
to `postgresql://app:app@db:5432/products` inside Docker. Override it with
`TEMPORAL_WORKER_DATABASE_URL` for a different application database. The smoke
Activity executes only `SELECT current_database(), 1` with a read-only transaction
and short connection/statement timeouts. No provider API keys are required.

## Local debugging

Install the backend with `python -m pip install -e ".[dev]"`. Stop the container
runner to ensure a local worker receives the smoke execution:

```text
docker compose stop temporal-agent-runner
python -m agent_runtime.temporal_agent_runner
```

In another terminal:

```text
python -m temporal.examples.smoke.client
```

Host defaults are `TEMPORAL_ADDRESS=localhost:7233`,
`TEMPORAL_NAMESPACE=llm-poc`, and `TEMPORAL_TASK_QUEUE=agent-runtime`.
The root `.env` is read without overriding existing environment variables.
The local worker uses the host `DATABASE_URL` from that environment, not the
Docker-specific `TEMPORAL_WORKER_DATABASE_URL`.

Smoke submission prints workflow/run IDs before waiting, then the database name
and result. `--workflow-id` permits a chosen ID; otherwise each run gets a new ID.
`--wait-timeout` defaults to 180 seconds. A client timeout does not cancel a
submitted workflow; use its printed ID to inspect it in the UI.

## Recovery and verification

Start a delayed smoke workflow, then restart both processes from another terminal:

```text
docker compose exec temporal-agent-runner python -m temporal.examples.smoke.client --delay-seconds 90
docker compose restart temporal-agent-runner temporal
```

The submitting shell may disconnect when its container restarts. The workflow
itself remains in PostgreSQL and completes after restart; inspect the same
workflow/run IDs in the UI. To keep the client connected, submit from the host
with `python -m temporal.examples.smoke.client --delay-seconds 90` instead.

To verify setup repeatability, run these while retaining the existing volume:

```text
docker compose run --rm --no-deps temporal-db-setup
docker compose run --rm --no-deps temporal-schema-setup
docker compose run --rm --no-deps temporal-namespace-setup
```

Never use `docker compose down -v` to restart: it deletes the shared PostgreSQL
volume, including application data. Namespace history retention is seven days.
Keep the initial 512 History Shards fixed after first startup. Upgrade Temporal
using its supported incremental upgrade process; do not simply change image tags.

Ordinary tests need no running Temporal server:

```text
python -m pytest backend/tests/temporal
```

To run the real workflow and replay its history, set
`TEMPORAL_INTEGRATION_TESTS=1` in the terminal and run the same tests. They expect
a running runner in the configured namespace and task queue. Logs:

```text
docker compose logs -f temporal-agent-runner temporal
```

## Next migration

### Agent request scaffold (not registered)

`backend/agent_runtime/temporal/` contains an `AgentRequestWorkflow` definition,
its `run_agent_request` Activity, and serializable request/reference dataclasses.
The Workflow delegates the entire request to the existing synchronous request
service, including authorization, context/state construction, execution, and
roundtrip persistence. Its input includes conversation/user IDs, a query, a
context limit (default five), and optional JSON-compatible geometadata. Its result
contains only canonical conversation and roundtrip IDs; answer/evidence retrieval
continues through application persistence.

These definitions are deliberately absent from the live runner's registrations.
There is no new submission endpoint, and the current request flow is unchanged.
Tests mock the request service; they do not run real agents or make provider calls.

The Activity has a 30-minute start-to-close timeout and one allowed attempt.
Retries are disabled because another attempt could duplicate roundtrips and tool
side effects. This does not make execution exactly-once or provide step-level
recovery. Cancellation or timeout does not guarantee that a running synchronous
agent stops, and a partial failure retains the existing service's persistence
behavior. Durable state, idempotency, and cooperative cancellation remain future
work before enabling real execution through this wrapper.

### Package boundaries

The Python packages separate reusable Temporal infrastructure from the application runner:

- `backend/temporal/configs/`: connection settings and environment loading.
- `backend/temporal/primitives/`: reusable worker lifecycle and health checks; no agent-runtime or smoke-job imports.
- `backend/temporal/examples/smoke/`: the example workflow, Activity, payloads, and submission CLI.
- `backend/agent_runtime/temporal_agent_runner.py`: application entry point that registers workflows and Activities with the shared worker.

Add future agent workflows and Activities under `agent_runtime` and register
them in its runner. Keep agent behavior out of the reusable `temporal` package.

Moving agents here will require durable execution-state storage, explicit
execution ownership, and idempotency for side effects. LLM calls, tools, database
access, and filesystem operations belong in Activities, not replayed Workflow
code. A whole-agent Activity alone would not provide step-level recovery.
