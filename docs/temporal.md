# Temporal

## File structure

```text
backend/
  temporal/
    configs/                     # Temporal connection settings
    primitives/                  # Shared worker and health-check helpers
    examples/smoke/              # Smoke workflow, Activity, models, and client
  agent_runtime/
    temporal/
      activities/                # Agent request Activities
      workflows/                 # Agent request workflows
      models.py                  # Temporal request/reference payloads
      client.py                  # Agent-specific Temporal request adapter
  temporal/
    client.py                    # Shared TemporalClient for all jobs
    temporal_agent_runner.py     # Registers workflows and starts the worker
```

## How it runs

Start the Temporal services and worker from the repository root:

```text
docker compose up -d --build temporal-agent-runner temporal-ui
```

The worker connects using:

```text
TEMPORAL_ADDRESS=localhost:7233
TEMPORAL_NAMESPACE=llm-poc
TEMPORAL_TASK_QUEUE=agent-runtime
```

`agent_runtime.temporal_agent_runner` registers the smoke workflow and the
agent-request workflow. Prompts run through this path:

```text
main.py
  -> temporal.client
  -> AgentRequestWorkflow
  -> run_agent_request Activity
  -> existing agent request service
  -> persisted AgentState and roundtrip
  -> Temporal result returned to main.py
```

The shared `temporal.client.TemporalClient` initializes the Temporal connection
from settings and standardizes starting, waiting, cancelling, terminating,
signalling, and querying any workflow. The agent runtime adapter adds the
agent-specific request and result conversion on top of it.

To run the worker locally, stop the Docker worker and run:

```text
python -m agent_runtime.temporal_agent_runner
```

The Temporal UI is available at <http://localhost:8080>.
