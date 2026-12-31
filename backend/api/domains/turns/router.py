from typing import Annotated
from http import HTTPStatus
import asyncio
from uuid import UUID
from fastapi import APIRouter, BackgroundTasks, Depends, Header, Query, Request
from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from api.dependencies import get_current_user_id
from api.schemas.common import Page, PaginationParams
from api.domains.conversations.schemas import Conversation, Message
from api.domains.turns.schemas import Feedback, FeedbackCreate, Question, QuestionAnswer, ReplayState, Source, Turn, TurnCreate, TurnEvent, TurnPhase, TurnStatus, TurnUsageSummary
from api.services import not_found, iso
from common.constants import JSON_MODE
from common.logging import fetch_llm_trace_for_roundtrip
from common.scoped_ids.repo_factory import get_scoped_id_repo
from llm.usage import build_llm_usage_payload
from agent_runtime.temporal.client import start_agent_request
from agent_runtime.temporal.models import AgentRequestInput
from agent_runtime.persistence.repository import AgentStateRepository
from agent_runtime.persistence.question_repository import AgentQuestionRepository
from agent_runtime.models.agent_question import AgentQuestionAnswer, AgentQuestionStatus, AgentQuestionUpdate
from agent_runtime.persistence.errors import AgentQuestionConflict
from agent_runtime.models.agent_lifecycle import AgentLifecycleStatus
from agent_runtime.constants import NodeName
from conversation.models.roundtrips import ConversationRoundtripStatus
from common.config import ROLE_ASSISTANT, ROLE_USER
from conversation.repository.repo_factory import get_conversation_repo, get_message_repo, get_roundtrip_feedback_repo
from conversation.replay import execute_replay, prepare_replay
from llm.repository.repo_factory import get_conversation_model_config_repo
from capabilities.registry.repository.message_repository import MessageToolRepository
from assets.models import AssetOrigin
from assets.repository.repo_factory import get_asset_repo

router = APIRouter(prefix="/api/v1", tags=["Turns"], dependencies=[Depends(get_current_user_id)])

SSE_POLL_INTERVAL_SECONDS = 0.5
SSE_HEARTBEAT_INTERVAL_SECONDS = 15.0
SSE_MAX_DURATION_SECONDS = 30 * 60

# Temporary fallback phase mapping. Eventually, the runtime should emit
# user-safe progress phrases from the agent as it reasons through the turn.
_PUBLIC_PHASES = {
    NodeName.LOAD_AGENTS.value: TurnPhase.PREPARING,
    NodeName.ENRICH_STATE.value: TurnPhase.PREPARING,
    NodeName.MAIN_REQUEST_STRATEGY.value: TurnPhase.PLANNING,
    NodeName.PLANNER.value: TurnPhase.PLANNING,
    NodeName.REASONER.value: TurnPhase.PLANNING,
    NodeName.CAPABILITY_DISCOVERY.value: TurnPhase.PLANNING,
    NodeName.ATTRIBUTE_DISCOVERY.value: TurnPhase.PLANNING,
    NodeName.EXECUTOR.value: TurnPhase.EXECUTING,
    NodeName.EVALUATOR.value: TurnPhase.EVALUATING,
    NodeName.COMPLETION_EVALUATOR.value: TurnPhase.EVALUATING,
    NodeName.VALIDATE_EXECUTION_RESULT.value: TurnPhase.EVALUATING,
    NodeName.SYNTHESIS.value: TurnPhase.SYNTHESIZING,
    NodeName.SYNTHESIZE.value: TurnPhase.SYNTHESIZING,
}


def _execution_progress(turn_id: UUID) -> dict[str, object] | None:
    try:
        state = AgentStateRepository().get_state(roundtrip_id=turn_id)
        if state is None:
            return None
        return {
            key: state[key]
            for key in ("status", "progress_node", "progress_message", "updated_at")
        }
    except Exception:
        return None


def _pending_questions(turn_id: UUID) -> list[Question]:
    state = AgentStateRepository().get_state(roundtrip_id=turn_id)
    state_id = state["id"] if state else None
    if state_id is None:
        return []
    return [
        Question(
            question_id=item.id,
            turn_id=turn_id,
            question=item.question,
            choices=item.choices,
            allow_other=item.allow_other,
            status=item.status.value,
            continuation_started=False,
        )
        for item in AgentQuestionRepository().search_questions(
            agent_state_id=state_id,
            status=AgentQuestionStatus.PENDING,
        )
    ]


def _turn_status(roundtrip) -> TurnStatus:
    # The roundtrip is the persisted conversational result. Once it is marked
    # completed, an older or more granular execution snapshot must not make
    # the client replace the authoritative answer with an error message.
    if roundtrip.status == ConversationRoundtripStatus.WAITING_FOR_INPUT:
        return TurnStatus.WAITING_FOR_INPUT
    if roundtrip.status == ConversationRoundtripStatus.COMPLETED:
        return TurnStatus.COMPLETED
    progress = _execution_progress(roundtrip.id)
    execution_status = str(progress.get("status")) if progress else ""
    if execution_status == AgentLifecycleStatus.PENDING.value:
        return TurnStatus.QUEUED
    public_statuses = {status.value for status in AgentLifecycleStatus if status != AgentLifecycleStatus.PENDING}
    if execution_status in public_statuses:
        return TurnStatus(execution_status)
    return TurnStatus.QUEUED


def _public_state_event(
    turn_id: UUID,
    *,
    sequence: int,
    status: TurnStatus,
    node: str | None = None,
    progress_message: str | None = None,
    questions: list[Question] | None = None,
) -> TurnEvent:
    phase = _PUBLIC_PHASES.get(node or "", TurnPhase(status.value))
    message = progress_message or status.value.replace("_", " ").capitalize()
    return TurnEvent(
        turn_id=turn_id,
        sequence=sequence,
        status=status,
        phase=phase,
        message=message,
        questions=questions or [],
    )


def _node_log_state_event(turn_id: UUID, log) -> TurnEvent:
    raw_status = (log.payload or {}).get("status")
    status = raw_status if raw_status in {status.value for status in AgentLifecycleStatus} else TurnStatus.RUNNING.value
    if status == AgentLifecycleStatus.PENDING.value:
        status = TurnStatus.QUEUED.value
    event = _public_state_event(
        turn_id,
        sequence=log.sequence,
        status=TurnStatus(status),
        node=log.node_name,
        progress_message=log.message,
    )
    return event.model_copy(update={"created_at": iso(log.created_at)})

def pagination(limit: int = Query(10, ge=1, le=100), before: str | None = None, after: str | None = None) -> PaginationParams:
    return PaginationParams(limit=limit, before=before, after=after)

def _roundtrip_turn(roundtrip) -> Turn:
    messages = get_message_repo().list_messages(roundtrip.id, include_internal=False, exclude_subagents=True)
    user_message = next((message for message in messages if message.role == ROLE_USER), None)
    assistant_message = next((message for message in reversed(messages) if message.role == ROLE_ASSISTANT), None)
    status = _turn_status(roundtrip)
    payload = assistant_message.payload if assistant_message else {}
    usage = build_llm_usage_payload(fetch_llm_trace_for_roundtrip(str(roundtrip.id)))
    usage_summary = usage.get("summary") if usage else None
    duration_ms = None
    if isinstance(payload, dict):
        raw_duration = payload.get("roundtrip_latency_ms")
        if raw_duration is None and isinstance(payload.get("data"), dict):
            raw_duration = payload["data"].get("roundtrip_latency_ms")
        if isinstance(raw_duration, (int, float)):
            duration_ms = int(raw_duration)
    provider = roundtrip.model_provider
    model = roundtrip.model
    return Turn(
        turn_id=roundtrip.id,
        conversation_id=roundtrip.conversation_id,
        status=status,
        answer=assistant_message.content if assistant_message else None,
        result_blocks=payload.get("result_blocks", []) if isinstance(payload, dict) else [],
        payload=payload if isinstance(payload, dict) else {},
        next_question=(roundtrip.metadata or {}).get("next_question"),
        provider=provider,
        model=model,
        duration_ms=duration_ms,
        usage=TurnUsageSummary.model_validate(usage_summary) if isinstance(usage_summary, dict) else None,
        created_at=iso(roundtrip.created_at),
        completed_at=iso(assistant_message.created_at) if assistant_message else None,
    )


def _attachment_metadata(asset_ids: list[UUID], user_id: str) -> dict[str, object]:
    if not asset_ids:
        return {}

    attachments = []
    for asset_id in asset_ids:
        asset = get_asset_repo().get_file(asset_id, user_id=user_id, origin=AssetOrigin.UPLOADED)
        if asset is None:
            raise not_found("File")
        attachments.append({
            "asset_id": str(asset.id),
            "filename": asset.name,
            "content_type": asset.mime_type,
        })
    return {"attachments": attachments}


@router.post("/conversations/{conversation_id}/turns", response_model=Turn, status_code=HTTPStatus.ACCEPTED, summary="Start an agent turn", description="Starts a turn in a conversation owned by the authenticated user.")
def create_turn(
    conversation_id: UUID,
    request: TurnCreate,
    background_tasks: BackgroundTasks,
    user_id: Annotated[str, Depends(get_current_user_id)],
) -> Turn:
    conversation = get_conversation_repo().get_conversation(conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise not_found("Conversation")

    attachment_metadata = _attachment_metadata(request.asset_ids, user_id)

    active_roundtrips = get_conversation_repo().list_roundtrips(
        [conversation_id],
        limit=50,
        newest_first=True,
        include_active=True,
    )
    active_roundtrips = sorted(
        [
            roundtrip
            for roundtrip in active_roundtrips
            if roundtrip.status
            in {
                ConversationRoundtripStatus.PENDING,
                ConversationRoundtripStatus.WAITING_FOR_INPUT,
            }
        ],
        key=lambda roundtrip: roundtrip.message_index,
        reverse=True,
    )[:1]
    if active_roundtrips:
        active_roundtrip = active_roundtrips[0]
        get_message_repo().create_message(
            active_roundtrip.id,
            kind="user",
            role=ROLE_USER,
            content=request.query,
            metadata={**request.metadata, **attachment_metadata, "steering": True},
        )
        return _roundtrip_turn(active_roundtrip)

    model_config = get_conversation_model_config_repo().resolve(conversation_id)
    roundtrip = get_conversation_repo().create_pending_roundtrip(
        conversation_id,
        request.query,
        model_provider=model_config.provider,
        model=model_config.model,
        metadata={**request.metadata, **attachment_metadata},
        user_message_metadata=attachment_metadata,
    )
    background_tasks.add_task(
        _start_temporal_turn,
        AgentRequestInput(
            conversation_id=str(conversation_id),
            user_id=user_id,
            query=request.query,
            geometadata=request.metadata.get("geometadata"),
            roundtrip_id=str(roundtrip.id),
            allow_questions=request.allow_questions,
        ),
    )
    return _roundtrip_turn(roundtrip)


def _start_temporal_turn(request: AgentRequestInput) -> None:
    try:
        asyncio.run(start_agent_request(request))
    except Exception as exc:
        # The turn remains queued so it can be retried/inspected while the
        # operational error is visible in the API process logs.
        print(f"Unable to start Temporal agent workflow: {exc}")

@router.get("/conversations/{conversation_id}/turns", response_model=Page[Turn], summary="List turn history")
def list_turns(conversation_id: UUID, page: Annotated[PaginationParams, Depends(pagination)], user_id: Annotated[str, Depends(get_current_user_id)]) -> Page[Turn]:
    conversation = get_conversation_repo().get_conversation(conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise not_found("Conversation")
    turns = get_conversation_repo().list_roundtrips([conversation_id], limit=page.limit + 1)
    return Page[Turn](items=[_roundtrip_turn(item) for item in turns[:page.limit]], has_more=len(turns) > page.limit)

@router.get("/turns/{turn_id}", response_model=Turn, summary="Get turn status/result")
def get_turn(turn_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> Turn:
    turn = get_conversation_repo().get_roundtrip(turn_id, user_id)
    if turn is None:
        raise not_found("Turn")
    return _roundtrip_turn(turn)

def _sse_event(
    data: TurnEvent,
    *,
    event_id: int | None = None,
) -> str:
    # SSE still needs a wire event name, but the application contract is one
    # typed turn event for progress and completion alike.
    lines = ["event: turn"]
    if event_id is not None:
        lines.append(f"id: {event_id}")
    serialized = data.model_dump_json(exclude_none=True)
    lines.append(f"data: {serialized}")
    return "\n".join(lines) + "\n\n"


@router.get("/turns/{turn_id}/events", response_class=StreamingResponse, summary="Stream turn progress via SSE")
def turn_events(
    turn_id: UUID,
    request: Request,
    user_id: Annotated[str, Depends(get_current_user_id)],
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    after: int | None = Query(default=None, ge=-1),
) -> StreamingResponse:
    repo = get_conversation_repo()
    turn = repo.get_roundtrip(turn_id, user_id)
    if turn is None:
        raise not_found("Turn")

    try:
        cursor = after if after is not None else int(last_event_id) if last_event_id is not None else None
    except ValueError:
        cursor = None

    async def events():
        started_at = asyncio.get_running_loop().time()
        last_heartbeat = started_at
        current_turn = turn
        event_cursor = cursor

        if event_cursor is None:
            existing_logs = repo.list_node_logs("roundtrip", turn_id)
            current_sequence = max((log.sequence for log in existing_logs), default=-1)
            progress = _execution_progress(turn_id)
            initial_status = _turn_status(current_turn)
            yield _sse_event(
                _public_state_event(
                    turn_id,
                    sequence=current_sequence,
                    status=initial_status,
                    node=(progress or {}).get("progress_node"),
                    progress_message=(progress or {}).get("progress_message"),
                    questions=_pending_questions(turn_id) if initial_status == TurnStatus.WAITING_FOR_INPUT else None,
                ),
                event_id=current_sequence,
            )
            event_cursor = current_sequence

        while True:
            if await request.is_disconnected():
                return
            if asyncio.get_running_loop().time() - started_at >= SSE_MAX_DURATION_SECONDS:
                yield _sse_event(
                    _public_state_event(
                        turn_id,
                        sequence=event_cursor if event_cursor is not None else -1,
                        status=TurnStatus.FAILED,
                        progress_message="The request timed out",
                    )
                )
                return

            current_turn = repo.get_roundtrip(turn_id, user_id)
            if current_turn is None:
                return
            new_logs = repo.list_node_logs("roundtrip", turn_id, after_sequence=event_cursor)
            for log in new_logs:
                event_cursor = log.sequence
                yield _sse_event(_node_log_state_event(turn_id, log), event_id=event_cursor)

            status = _turn_status(current_turn)
            pending_questions = _pending_questions(turn_id) if status == TurnStatus.WAITING_FOR_INPUT else []
            if status in {
                TurnStatus.PAUSED,
                TurnStatus.COMPLETED,
                TurnStatus.FAILED,
                TurnStatus.CANCELLED,
            } or (status == TurnStatus.WAITING_FOR_INPUT and pending_questions):
                final_turn = _roundtrip_turn(current_turn)
                final_event = _public_state_event(
                    turn_id,
                    sequence=event_cursor if event_cursor is not None else -1,
                    status=status,
                    progress_message=status.value.replace("_", " ").capitalize(),
                    questions=pending_questions,
                ).model_copy(update={
                    "turn": final_turn if status in {TurnStatus.COMPLETED, TurnStatus.FAILED, TurnStatus.CANCELLED} else None,
                    "created_at": final_turn.completed_at or final_turn.created_at,
                })
                yield _sse_event(final_event, event_id=event_cursor)
                return

            now = asyncio.get_running_loop().time()
            if now - last_heartbeat >= SSE_HEARTBEAT_INTERVAL_SECONDS:
                yield ": heartbeat\n\n"
                last_heartbeat = now
            await asyncio.sleep(SSE_POLL_INTERVAL_SECONDS)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@router.get("/turns/{turn_id}/sources", response_model=list[Source], summary="Get evidence/source cards")
def turn_sources(turn_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> list[Source]:
    turn = get_conversation_repo().get_roundtrip(turn_id, user_id)
    if turn is None:
        raise not_found("Turn")
    messages = get_message_repo().list_messages(turn_id, include_internal=False, exclude_subagents=True)
    scoped_id_repository = get_scoped_id_repo()
    sources = []
    seen: set[str] = set()
    for message in messages:
        payload = message.payload or {}
        evidence_by_id = payload.get("evidence_by_id", {})
        if not isinstance(evidence_by_id, dict):
            continue
        used_ids = payload.get("used_evidence_ids")
        ordered_ids = used_ids if isinstance(used_ids, list) else list(evidence_by_id)
        for evidence_id in ordered_ids:
            if not isinstance(evidence_id, str) or evidence_id in seen:
                continue
            item = evidence_by_id.get(evidence_id)
            if not isinstance(item, dict):
                continue
            evidence_reference = item.get("id") if isinstance(item.get("id"), str) else evidence_id
            scoped_id = scoped_id_repository.resolve_to_scoped_id(
                "evidence",
                [evidence_reference], user_id=user_id,
            ).get(evidence_reference, evidence_reference)
            if scoped_id in seen:
                continue
            data = item.get("data") if isinstance(item.get("data"), dict) else {}
            urls = data.get("urls") if isinstance(data.get("urls"), list) else []
            first_url = next(
                (
                    value if isinstance(value, str) else value.get("url")
                    for value in urls
                    if isinstance(value, str) or (isinstance(value, dict) and value.get("url"))
                ),
                None,
            )
            sources.append(Source(
                source_id=scoped_id,
                title=str(data.get("title") or item.get("summary") or scoped_id),
                url=first_url,
                excerpt=str(item.get("summary") or ""),
                metadata={"source": item.get("source"), "type": item.get("type")},
            ))
            seen.add(scoped_id)
    return sources

@router.get("/turns/{turn_id}/questions", response_model=list[Question], summary="Get pending agent questions")
def turn_questions(turn_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> list[Question]:
    if get_conversation_repo().get_roundtrip(turn_id, user_id) is None:
        raise not_found("Turn")
    return _pending_questions(turn_id)


def _question_for_user(question_id: UUID, user_id: str):
    question_repository = AgentQuestionRepository()
    question = question_repository.get_question(question_id)
    if question is None:
        raise not_found("Question")
    state = AgentStateRepository().get_state(state_id=question.agent_state_id)
    roundtrip_id = state["roundtrip_id"] if state else None
    if roundtrip_id is None:
        raise not_found("Question")
    roundtrip = get_conversation_repo().get_roundtrip(roundtrip_id, user_id)
    if roundtrip is None:
        raise not_found("Question")
    return question_repository, question, roundtrip_id


def _question_response(
    question,
    turn_id: UUID,
    *,
    continuation_started: bool = False,
) -> Question:
    return Question(
        question_id=question.id,
        turn_id=turn_id,
        question=question.question,
        choices=question.choices,
        allow_other=question.allow_other,
        status=question.status.value,
        continuation_started=continuation_started,
    )

@router.post("/questions/{question_id}/answer", response_model=Question, summary="Submit an answer to a question")
def answer_question(
    question_id: UUID,
    request: QuestionAnswer,
    background_tasks: BackgroundTasks,
    user_id: Annotated[str, Depends(get_current_user_id)],
) -> Question:
    question_repository, _, turn_id = _question_for_user(question_id, user_id)
    try:
        question = question_repository.get_question(question_id)
        if question is None or question.status != AgentQuestionStatus.PENDING:
            raise AgentQuestionConflict("Question is not pending")
        updated = question_repository.update_questions([
            AgentQuestionUpdate(
                question_id=question_id,
                status=AgentQuestionStatus.ANSWERED,
                answer=request.answer,
            ),
        ])
        if not updated:
            raise AgentQuestionConflict("Question is not pending")
        answered = updated[0]
    except AgentQuestionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    state = AgentStateRepository().get_state(roundtrip_id=turn_id)
    state_id = state["id"] if state else None
    pending_questions = (
        question_repository.search_questions(
            agent_state_id=state_id,
            status=AgentQuestionStatus.PENDING,
        )
        if state_id is not None
        else []
    )
    continuation_started = False
    if not pending_questions:
        roundtrip = get_conversation_repo().get_roundtrip(turn_id, user_id)
        if roundtrip is not None:
            answered_questions = question_repository.search_questions(
                agent_state_id=state_id,
                status=AgentQuestionStatus.ANSWERED,
            )
            question_answers = [
                AgentQuestionAnswer(
                    question_id=item.id,
                    question=item.question,
                    answer=item.answer,
                )
                for item in answered_questions
                if item.answer is not None
            ]
            MessageToolRepository().complete_question_tool_response(roundtrip.id, question_answers)
            messages = get_message_repo().list_messages(
                turn_id,
                include_internal=False,
                exclude_subagents=True,
            )
            user_message = next((message for message in messages if message.role == ROLE_USER), None)
            if user_message is not None:
                get_conversation_repo().update_roundtrip_status(
                    turn_id,
                    ConversationRoundtripStatus.PENDING,
                )
                background_tasks.add_task(
                    _start_temporal_turn,
                    AgentRequestInput(
                        conversation_id=str(roundtrip.conversation_id),
                        user_id=user_id,
                        query=user_message.content,
                        roundtrip_id=str(turn_id),
                    ),
                )
                continuation_started = True
    return _question_response(
        answered,
        turn_id,
        continuation_started=continuation_started,
    )

@router.post("/questions/{question_id}/cancel", response_model=Question, summary="Cancel a pending question")
def cancel_question(question_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> Question:
    question_repository, _, turn_id = _question_for_user(question_id, user_id)
    try:
        cancelled = question_repository.cancel(question_id)
    except AgentQuestionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _question_response(cancelled, turn_id)

@router.get("/turns/{turn_id}/feedback", response_model=Feedback | None, summary="Get answer feedback")
def get_feedback(turn_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> Feedback | None:
    if get_conversation_repo().get_roundtrip(turn_id, user_id) is None:
        raise not_found("Turn")
    feedback = get_roundtrip_feedback_repo().get(turn_id)
    return None if feedback is None else Feedback(turn_id=turn_id, rating=1 if feedback.met_expectation else -1, comment=feedback.reason)

@router.put("/turns/{turn_id}/feedback", response_model=Feedback, summary="Create or update feedback")
def put_feedback(turn_id: UUID, request: FeedbackCreate, user_id: Annotated[str, Depends(get_current_user_id)]) -> Feedback:
    if get_conversation_repo().get_roundtrip(turn_id, user_id) is None:
        raise not_found("Turn")
    saved = get_roundtrip_feedback_repo().upsert(turn_id, request.rating == 1, reason=request.comment)
    return Feedback(turn_id=turn_id, rating=1 if saved.met_expectation else -1, comment=saved.reason)

@router.post("/turns/{turn_id}/replay", response_model=ReplayState, summary="Prepare a replay")
def replay_turn(
    turn_id: UUID,
    user_id: Annotated[str, Depends(get_current_user_id)],
) -> ReplayState:
    try:
        prepared_replay = prepare_replay(turn_id, user_id)
        populated_replay = execute_replay(prepared_replay)
    except ValueError:
        raise not_found("Turn")

    repo = get_conversation_repo()
    replay_conversation = repo.get_conversation(UUID(populated_replay.conversation_id))
    if replay_conversation is None:
        raise not_found("Conversation")

    messages = []
    for message in get_message_repo().list_messages(
        conversation_ids=[replay_conversation.id],
        include_internal=False,
        exclude_subagents=True,
    ):
        replay_roundtrip = repo.get_roundtrip(message.roundtrip_id) if message.roundtrip_id else None
        metadata = dict(message.metadata or {})
        if replay_roundtrip is not None:
            if replay_roundtrip.model_provider:
                metadata["provider"] = replay_roundtrip.model_provider
            if replay_roundtrip.model:
                metadata["model"] = replay_roundtrip.model
        messages.append(Message(
            message_id=message.id,
            roundtrip_id=message.roundtrip_id,
            conversation_id=replay_conversation.id,
            role=message.role,
            content=message.content,
            created_at=iso(message.created_at),
            metadata=metadata,
            payload=message.payload if message.role == ROLE_ASSISTANT else {},
        ))
    return ReplayState(
        conversation=Conversation(
            conversation_id=replay_conversation.id,
            user_id=replay_conversation.user_id,
            title=replay_conversation.title,
            metadata=replay_conversation.metadata.model_dump(mode=JSON_MODE),
            created_at=iso(replay_conversation.created_at),
            updated_at=iso(replay_conversation.updated_at),
            model_provider=replay_conversation.model_provider,
            model=replay_conversation.model,
        ),
        messages=messages,
        prompt=populated_replay.user_prompt,
    )

@router.get("/turns/{turn_id}/logs", response_model=Page[dict], summary="Get execution logs")
def turn_logs(turn_id: UUID, page: Annotated[PaginationParams, Depends(pagination)], user_id: Annotated[str, Depends(get_current_user_id)]) -> Page[dict]:
    if get_conversation_repo().get_roundtrip(turn_id, user_id) is None:
        raise not_found("Turn")
    logs = [log.__dict__ for log in get_conversation_repo().list_node_logs("roundtrip", turn_id)]
    return Page[dict](items=logs[:page.limit], has_more=len(logs) > page.limit)
