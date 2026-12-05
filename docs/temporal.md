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

`agent_runtime.temporal_agent_runner` registers:

- `SmokeWorkflow` and its database-check Activity.
- `AgentRequestWorkflow` and its `run_agent_request` Activity.

An agent request runs as follows:

```text
client submits AgentRequestWorkflow
        |
workflow schedules run_agent_request
        |
Activity runs the existing agent request service
        |
AgentState is persisted by the application
        |
Activity returns conversation, roundtrip, and execution IDs
```

To run the worker locally, stop the Docker worker and run:

```text
python -m agent_runtime.temporal_agent_runner
```

The Temporal UI is available at <http://localhost:8080>.
