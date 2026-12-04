from enum import StrEnum


class AgentLifecycleStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_INPUT = "waiting_for_input"
    COMPLETED = "completed"
    FAILED = "failed"


INITIAL_MESSAGE_CURSOR = -1
UNSAVED_REVISION = 0
