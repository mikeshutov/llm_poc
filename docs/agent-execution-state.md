# Agent execution state

`AgentState` separates execution bookkeeping from its working data:

- `state.execution`: ID, immediate parent ID, lifecycle status, message cursor, and revision.
- `state.progress`: current phase and explicitly supplied user-facing message.
- Inputs, profile, context, results, checkpoints, and executed `substates` remain on `AgentState`.

The repository flattens execution and progress into the existing indexed columns;
they are not duplicated in the JSONB working-data snapshot. No database layout
change is needed for this grouping. Independently loaded executions have independent
bookkeeping objects; graph reconstructions of the same run share its bookkeeping.

`AgentState.save_state()` saves one execution, using an optimistic revision.
`AgentState.load_state(execution_id)` restores that execution and its executed
substate tree. Loading does not run a strategy, replay tools, or resume a request.
Tools must still be registered; missing executables fail explicitly. Model clients
are recreated from the saved profile and conversation model settings.

`AgentStateRepository.get_main_state_id(roundtrip_id)` looks up the root.
`load_main_state(roundtrip_id, **load_options)` loads its tree using the same
options as repository `load`. Conversation code only needs the root reference.

Each child has a fresh execution ID and its immediate parent's ID. Agents are
registered tools, not prebuilt states. Dispatch creates a child execution from
the registered tool's profile; `substates` contains only actual executions.
Snapshots preserve agent-tool configurations so they can be registered on reload.
Saving a parent never writes its children's snapshots.

Real requests save their root before discovery. Reasoning, planning, evaluation,
tool phases, successful checkpoints, and terminal outcomes save state. Parallel
delegates write their own rows; only the controlling executor updates parent
progress. Persistence errors stop execution instead of becoming tool errors.
Loading requires the usual provider credentials in the environment; credentials
and live clients are not part of snapshots. Snapshots are not truncated and
unsupported values cause a persistence error.

## Cursor and progress

Messages have a conversation-wide `message_index` in addition to roundtrip-local
`sequence`. Both are allocated using database counters in the insert statement.
Roundtrip turn indexes also use a counter, including when copying turns.

The root's `message_cursor` starts at its triggering user message. Children inherit
it. The cursor means **latest user message incorporated**, not the latest tool
result or the next unread index. Progress and checkpoint saves never move it.

`ConversationRepository.list_user_messages_after(conversation_id, message_cursor)`
returns newer user messages in index order, without consuming them. Automatic
steering, message injection, cancellation, frontend polling, and Temporal execution
are not implemented here. Latest phase/message fields contain deterministic,
user-safe labels rather than reasoning, arguments, or provider errors.

Tool-specific labels live on registered `Tool.progress_message` definitions.
The executor records them under `ProgressPhase.TOOLS`; tools without a label leave
progress unchanged. Concurrent batches combine only the messages supplied by their
tools. Runtime operations provide their own messages explicitly; there is no
central fallback mapping. Lifecycle remains runtime-owned.

## User question scaffolding

`agent_question` stores questions separately from execution snapshots. Each row
belongs to the execution that asked it; a shared `request_id` groups a batch of
questions. Questions support optional choices and the `pending`, `answered`, and
`cancelled` statuses. Answers retain their text and can reference a user message
in the owning conversation. Deleting the execution cascades to its questions.

`AgentQuestionRepository` supports creation, lookup, answering, cancellation, and
`list_pending(main_state_id)` across the root's entire execution tree. Answering
and cancellation are conditional writes: a closed question cannot be overwritten.
Callers must authorize access before exposing questions or accepting responses.

The lifecycle and progress enums support `WAITING_FOR_INPUT`. Question operations
do not update execution snapshots, revisions, lifecycle, or message cursors.
Receiving an answer is not acknowledgement that the agent has incorporated it.
The future question tool will coordinate question creation and waiting state;
there is no tool, UI, automatic pause/resume, or response injection yet. Merely
setting the waiting status does not suspend the existing execution loop.

## Rollout

Apply `backend/db/migrations/035_agent_execution_state.sql` through the normal
application migration process before running the updated application. It backfills
message indexes and counters, enforces message ownership, and creates the execution
table. It does not create historical execution snapshots or change message content.
The migration is not automatically executed by the application or unit tests.

Then apply `backend/db/migrations/036_agent_questions.sql` through the normal
migration process. It adds question storage and permits the waiting lifecycle
status. No live migration is executed as part of this scaffolding.

Apply `backend/db/migrations/037_tool_owned_progress.sql` next. It maps previously
stored tool-specific phases to `tools` without changing their progress messages.

Optional PostgreSQL integration tests live in
`backend/tests/integration/test_agent_state_database.py` and
`backend/tests/integration/test_agent_question_database.py`. They require an explicit
`AGENT_STATE_TEST_DATABASE_URL` pointing to a disposable test database with
pgvector. Each test creates and drops its own schema; application tables are not
used. Without that setting they are skipped. Unit tests use mocked connections.
