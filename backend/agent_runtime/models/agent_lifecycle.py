from enum import StrEnum


class AgentLifecycleStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_INPUT = "waiting_for_input"
    COMPLETED = "completed"
    FAILED = "failed"

    @property
    def progress_message(self) -> str:
        return {
            self.PENDING: "Preparing your request",
            self.RUNNING: "Working on your request",
            self.WAITING_FOR_INPUT: "Waiting for your answer",
            self.COMPLETED: "Request complete",
            self.FAILED: "Unable to complete your request",
        }[self]


INITIAL_MESSAGE_CURSOR = -1
UNSAVED_REVISION = 0
