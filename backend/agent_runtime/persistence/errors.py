class AgentStatePersistenceError(RuntimeError):
    """Execution cannot continue safely after a state persistence failure."""


class AgentStateRevisionConflict(AgentStatePersistenceError):
    """Another writer has saved a newer revision of this execution."""
