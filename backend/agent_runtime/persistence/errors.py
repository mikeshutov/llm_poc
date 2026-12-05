class AgentStatePersistenceError(RuntimeError):
    """Execution cannot continue safely after a state persistence failure."""


class AgentStateRevisionConflict(AgentStatePersistenceError):
    """Another writer has saved a newer revision of this execution."""


class AgentQuestionPersistenceError(AgentStatePersistenceError):
    """A durable question could not be stored or retrieved."""


class AgentQuestionConflict(AgentQuestionPersistenceError):
    """The question is missing, no longer pending, or the reply message is invalid."""
