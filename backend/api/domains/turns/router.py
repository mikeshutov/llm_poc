from typing import Annotated
from http import HTTPStatus
from uuid import UUID
from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse
from api.dependencies import get_current_user_id
from api.schemas.common import Page, PaginationParams
from api.domains.turns.schemas import Feedback, FeedbackCreate, Question, QuestionAnswer, Source, Turn, TurnCreate
from api.services import not_found, iso
from conversation.models.conversation_models import ConversationRoundtripStatus
from conversation.repository.repo_factory import get_conversation_repo

router = APIRouter(prefix="/api/v1", tags=["Turns"], dependencies=[Depends(get_current_user_id)])

def pagination(limit: int = Query(10, ge=1, le=100), before: str | None = None, after: str | None = None) -> PaginationParams:
    return PaginationParams(limit=limit, before=before, after=after)

def _roundtrip_turn(roundtrip) -> Turn:
    messages = get_conversation_repo().list_messages(roundtrip.id, include_internal=False, exclude_subagents=True)
    user_message = next((message for message in messages if message.role == "user"), None)
    assistant_message = next((message for message in reversed(messages) if message.role == "assistant"), None)
    status = "completed" if roundtrip.status == ConversationRoundtripStatus.COMPLETED else "queued"
    payload = assistant_message.payload if assistant_message else {}
    return Turn(
        turn_id=roundtrip.id,
        conversation_id=roundtrip.conversation_id,
        status=status,
        answer=assistant_message.content if assistant_message else None,
        result_blocks=payload.get("result_blocks", []) if isinstance(payload, dict) else [],
        next_question=(roundtrip.metadata or {}).get("next_question"),
        created_at=iso(roundtrip.created_at),
        completed_at=iso(assistant_message.created_at) if assistant_message else None,
    )


@router.post("/conversations/{conversation_id}/turns", response_model=Turn, status_code=HTTPStatus.ACCEPTED, summary="Start an agent turn", description="Starts a turn in a conversation owned by the authenticated user.")
def create_turn(conversation_id: UUID, request: TurnCreate, user_id: Annotated[str, Depends(get_current_user_id)]) -> Turn:
    conversation = get_conversation_repo().get_conversation(conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise not_found("Conversation")
    roundtrip = get_conversation_repo().create_pending_roundtrip(conversation_id, request.query, metadata=request.metadata)
    return _roundtrip_turn(roundtrip)

@router.get("/conversations/{conversation_id}/turns", response_model=Page[Turn], summary="List turn history")
def list_turns(conversation_id: UUID, page: Annotated[PaginationParams, Depends(pagination)], user_id: Annotated[str, Depends(get_current_user_id)]) -> Page[Turn]:
    conversation = get_conversation_repo().get_conversation(conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise not_found("Conversation")
    turns = get_conversation_repo().list_roundtrips(conversation_id, limit=page.limit + 1)
    return Page[Turn](items=[_roundtrip_turn(item) for item in turns[:page.limit]], has_more=len(turns) > page.limit)

@router.get("/turns/{turn_id}", response_model=Turn, summary="Get turn status/result")
def get_turn(turn_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> Turn:
    turn = get_conversation_repo().get_roundtrip_for_user(turn_id, user_id)
    if turn is None:
        raise not_found("Turn")
    return _roundtrip_turn(turn)

@router.get("/turns/{turn_id}/events", response_class=StreamingResponse, summary="Stream turn progress via SSE")
def turn_events(turn_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> StreamingResponse:
    turn = get_conversation_repo().get_roundtrip_for_user(turn_id, user_id)
    if turn is None:
        raise not_found("Turn")

    async def events():
        current = _roundtrip_turn(turn)
        yield f"event: turn\ndata: {current.model_dump_json()}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

@router.get("/turns/{turn_id}/sources", response_model=list[Source], summary="Get evidence/source cards")
def turn_sources(turn_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> list[Source]:
    turn = get_conversation_repo().get_roundtrip_for_user(turn_id, user_id)
    if turn is None:
        raise not_found("Turn")
    messages = get_conversation_repo().list_messages(turn_id, include_internal=False, exclude_subagents=True)
    sources = []
    for message in messages:
        for item in (message.payload or {}).get("sources", []):
            if isinstance(item, dict) and item.get("source_id"):
                sources.append(Source.model_validate(item))
    return sources

@router.get("/turns/{turn_id}/questions", response_model=list[Question], summary="Get pending agent questions")
def turn_questions(turn_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> list[Question]:
    if get_conversation_repo().get_roundtrip_for_user(turn_id, user_id) is None:
        raise not_found("Turn")
    return []

@router.post("/questions/{question_id}/answer", response_model=Question, summary="Answer and resume a question")
def answer_question(question_id: UUID, request: QuestionAnswer, user_id: Annotated[str, Depends(get_current_user_id)]) -> Question:
    raise not_found("Question")

@router.post("/questions/{question_id}/cancel", response_model=Question, summary="Cancel a pending question")
def cancel_question(question_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> Question:
    raise not_found("Question")

@router.get("/turns/{turn_id}/feedback", response_model=Feedback | None, summary="Get answer feedback")
def get_feedback(turn_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> Feedback | None:
    if get_conversation_repo().get_roundtrip_for_user(turn_id, user_id) is None:
        raise not_found("Turn")
    feedback = get_conversation_repo().get_roundtrip_feedback(turn_id)
    return None if feedback is None else Feedback(turn_id=turn_id, rating=1 if feedback.met_expectation else -1, comment=feedback.reason)

@router.put("/turns/{turn_id}/feedback", response_model=Feedback, summary="Create or update feedback")
def put_feedback(turn_id: UUID, request: FeedbackCreate, user_id: Annotated[str, Depends(get_current_user_id)]) -> Feedback:
    if get_conversation_repo().get_roundtrip_for_user(turn_id, user_id) is None:
        raise not_found("Turn")
    saved = get_conversation_repo().upsert_roundtrip_feedback(turn_id, request.rating == 1, reason=request.comment)
    return Feedback(turn_id=turn_id, rating=1 if saved.met_expectation else -1, comment=saved.reason)

@router.post("/turns/{turn_id}/replay", response_model=Turn, status_code=HTTPStatus.ACCEPTED, summary="Start a replay")
def replay_turn(turn_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> Turn:
    source = get_conversation_repo().get_roundtrip_for_user(turn_id, user_id)
    if source is None:
        raise not_found("Turn")
    messages = get_conversation_repo().list_messages(turn_id, include_internal=False, exclude_subagents=True)
    prompt = next((message.content for message in messages if message.role == "user"), None)
    if not prompt:
        raise not_found("Turn prompt")
    replay = get_conversation_repo().create_pending_roundtrip(source.conversation_id, prompt, metadata={"replay_of": str(turn_id)})
    return _roundtrip_turn(replay)

@router.get("/turns/{turn_id}/logs", response_model=Page[dict], summary="Get execution logs")
def turn_logs(turn_id: UUID, page: Annotated[PaginationParams, Depends(pagination)], user_id: Annotated[str, Depends(get_current_user_id)]) -> Page[dict]:
    if get_conversation_repo().get_roundtrip_for_user(turn_id, user_id) is None:
        raise not_found("Turn")
    logs = [log.__dict__ for log in get_conversation_repo().list_node_logs("roundtrip", turn_id)]
    return Page[dict](items=logs[:page.limit], has_more=len(logs) > page.limit)
