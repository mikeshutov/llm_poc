from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
<<<<<<< HEAD
from agent_runtime.context import current_agent_state
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
from agent_runtime.models.agent_question import (
    AgentQuestionRequest,
    AgentQuestionToolResult,
    QUESTION_TOOL_NAME,
)
=======

from agent_runtime.context import current_agent_state
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
>>>>>>> 19d69d23 (questions endpoints and tooling)
from agent_runtime.persistence.question_repository import AgentQuestionRepository
from agent_runtime.persistence.repository import AgentStateRepository


<<<<<<< HEAD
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
=======
class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, description="The question that should be shown to the user.")
    choices: list[str] | None = Field(default=None, min_length=1, description="Optional choices the user can select.")


class AskQuestionsArgs(BaseModel):
    questions: list[QuestionRequest] = Field(min_length=1, description="Questions that must be answered before continuing.")


def _ask_questions(questions: list[QuestionRequest]) -> dict[str, object]:
    state = current_agent_state.get()
    if state is None or state.execution_context.roundtrip_id is None:
        raise ValueError("Questions require an active agent run.")
>>>>>>> 19d69d23 (questions endpoints and tooling)
    roundtrip_id = state.execution_context.roundtrip_id
    main_state_id = AgentStateRepository().get_main_state_id(roundtrip_id)
    if main_state_id is None:
        raise ValueError("The active agent execution has not been persisted.")
    repository = AgentQuestionRepository()
<<<<<<< HEAD
    persisted = [
        repository.create_question(main_state_id, item.question, choices=item.choices)
        for item in questions
    ]
    state.update_progress(None, status=AgentLifecycleStatus.WAITING_FOR_INPUT)
    return AgentQuestionToolResult(questions=persisted)
=======
    persisted = [repository.create(main_state_id, item.question, choices=item.choices) for item in questions]
    state.execution.status = AgentLifecycleStatus.WAITING_FOR_INPUT
    state.update_progress(None, message="Waiting for your answer")
    return {
        "questions": [
            {
                "question_id": str(item.id),
                "turn_id": str(roundtrip_id),
                "question": item.question,
                "choices": item.choices,
                "status": item.status.value,
            }
            for item in persisted
        ]
    }
>>>>>>> 19d69d23 (questions endpoints and tooling)


ASK_QUESTIONS_TOOL = StructuredTool.from_function(
    func=_ask_questions,
<<<<<<< HEAD
    name=QUESTION_TOOL_NAME,
=======
    name="ask_questions",
>>>>>>> 19d69d23 (questions endpoints and tooling)
    description=(
        "Ask the user one or more questions when required information is missing. "
        "Pass all required questions in the questions array. The request pauses until the user answers."
    ),
    args_schema=AskQuestionsArgs,
)
