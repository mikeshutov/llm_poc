# Agent execution state

Each roundtrip has one main `AgentState`, which owns the tree of executed substates.
Execution bookkeeping lives in `state.execution`, user-facing progress in `state.progress`, and working data remains on the agent state.
`save_state()` persists one execution; `load_state()` restores its state and executed children without resuming execution.
Questions and answers are stored separately for future user interaction; the question tool and pause/resume behavior are not implemented yet.
