from typing import Annotated
from http import HTTPStatus
from uuid import UUID
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from api.dependencies import get_current_user_id
from api.schemas.common import Page, PaginationParams
from api.schemas.domains import Feedback, FeedbackCreate, Question, QuestionAnswer, Source, Turn, TurnCreate
from api.common.exceptions import not_implemented

router = APIRouter(prefix="/api/v1", tags=["Turns"], dependencies=[Depends(get_current_user_id)])

def pagination(limit: int = Query(10, ge=1, le=100), before: str | None = None, after: str | None = None) -> PaginationParams:
    return PaginationParams(limit=limit, before=before, after=after)

@router.post("/conversations/{conversation_id}/turns", response_model=Turn, status_code=HTTPStatus.ACCEPTED, summary="Start an agent turn", description="Starts a turn in a conversation owned by the authenticated user.")
def create_turn(conversation_id: UUID, request: TurnCreate) -> None:
    not_implemented("Turn creation")

@router.get("/conversations/{conversation_id}/turns", response_model=Page[Turn], summary="List turn history")
def list_turns(conversation_id: UUID, page: Annotated[PaginationParams, Depends(pagination)]) -> None:
    not_implemented("Turn listing")

@router.get("/turns/{turn_id}", response_model=Turn, summary="Get turn status/result")
def get_turn(turn_id: UUID) -> None:
    not_implemented("Turn retrieval")

@router.get("/turns/{turn_id}/events", response_class=StreamingResponse, summary="Stream turn progress via SSE")
def turn_events(turn_id: UUID) -> None:
    not_implemented("Turn event stream")

@router.get("/turns/{turn_id}/sources", response_model=list[Source], summary="Get evidence/source cards")
def turn_sources(turn_id: UUID) -> None:
    not_implemented("Turn sources")

@router.get("/turns/{turn_id}/questions", response_model=list[Question], summary="Get pending agent questions")
def turn_questions(turn_id: UUID) -> None:
    not_implemented("Turn questions")

@router.post("/questions/{question_id}/answer", response_model=Question, summary="Answer and resume a question")
def answer_question(question_id: UUID, request: QuestionAnswer) -> None:
    not_implemented("Question answer")

@router.post("/questions/{question_id}/cancel", response_model=Question, summary="Cancel a pending question")
def cancel_question(question_id: UUID) -> None:
    not_implemented("Question cancellation")

@router.get("/turns/{turn_id}/feedback", response_model=Feedback | None, summary="Get answer feedback")
def get_feedback(turn_id: UUID) -> None:
    not_implemented("Feedback retrieval")

@router.put("/turns/{turn_id}/feedback", response_model=Feedback, summary="Create or update feedback")
def put_feedback(turn_id: UUID, request: FeedbackCreate) -> None:
    not_implemented("Feedback update")

@router.post("/turns/{turn_id}/replay", response_model=Turn, status_code=HTTPStatus.ACCEPTED, summary="Start a replay")
def replay_turn(turn_id: UUID) -> None:
    not_implemented("Turn replay")

@router.get("/turns/{turn_id}/logs", response_model=Page[dict], summary="Get execution logs")
def turn_logs(turn_id: UUID, page: Annotated[PaginationParams, Depends(pagination)]) -> None:
    not_implemented("Execution logs")
