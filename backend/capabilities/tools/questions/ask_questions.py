from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent_runtime.context import current_agent_state
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
from agent_runtime.models.agent_question import (
    AgentQuestionRequest,
    AgentQuestionToolResult,
    QUESTION_TOOL_NAME,
)
from agent_runtime.persistence.question_repository import AgentQuestionRepository
from agent_runtime.persistence.repository import AgentStateRepository


class AskQuestionsArgs(BaseModel):
    questions: list[AgentQuestionRequest] = Field(
        min_length=1,
        description="Questions and or clarifications that are needed before continuing to answer.",
    )


def _ask_questions(questions: list[AgentQuestionRequest]) -> AgentQuestionToolResult:
    state = current_agent_state.get()
    if state is None or state.execution_context.roundtrip_id is None:
        raise ValueError("Questions require an active agent run.")
    if not state.execution_context.allow_questions:
        raise ValueError("Questions are disabled for this request.")
    roundtrip_id = state.execution_context.roundtrip_id
    persisted_state = AgentStateRepository().get_state(roundtrip_id=roundtrip_id)
    main_state_id = persisted_state["id"] if persisted_state else None
    if main_state_id is None:
        raise ValueError("The active agent execution has not been persisted.")
    repository = AgentQuestionRepository()
    persisted = [
        repository.create_question(
            main_state_id,
            item.question,
            choices=item.choices,
            allow_other=item.allow_other,
        )
        for item in questions
    ]
    # Keep the active AgentState object from the context. The repository lookup
    # above returns a row dictionary used only to identify the persisted state.
    state.update_progress(None, status=AgentLifecycleStatus.WAITING_FOR_INPUT)
    return AgentQuestionToolResult(questions=persisted)


ASK_QUESTIONS_TOOL = StructuredTool.from_function(
    func=_ask_questions,
    name=QUESTION_TOOL_NAME,
    description=(
        "Ask the user one or more questions when required information is missing. "
        "Pass all required questions in the questions array. Set allow_other when a custom answer should be accepted "
        "in addition to the listed choices. The request pauses until the user answers."
    ),
    args_schema=AskQuestionsArgs,
)


__all__ = ["ASK_QUESTIONS_TOOL", "AskQuestionsArgs"]
