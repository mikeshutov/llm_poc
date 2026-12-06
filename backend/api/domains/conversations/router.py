from typing import Annotated
from http import HTTPStatus
from uuid import UUID
from fastapi import APIRouter, Depends, Query
from api.dependencies import get_current_user_id
from api.schemas.common import Page, PaginationParams
from api.domains.conversations.schemas import Conversation, ConversationCreate, ConversationUpdate, Message, ModelConfig
from api.services import not_found, page, iso
from conversation.models.conversation import ConversationMetadata
from conversation.repository.repo_factory import get_conversation_repo
from llm.repository.repo_factory import get_conversation_model_config_repo
from common.logging import fetch_llm_trace_for_roundtrip
from common.config import ROLE_ASSISTANT
from llm.usage import build_llm_usage_payload
from personalization.profile.repository.repo_factory import get_user_profile_repo

router = APIRouter(prefix="/api/v1/conversations", tags=["Conversations"], dependencies=[Depends(get_current_user_id)])

def pagination(limit: int = Query(10, ge=1, le=100), before: str | None = None, after: str | None = None) -> PaginationParams:
    return PaginationParams(limit=limit, before=before, after=after)

def _to_conversation(value) -> Conversation:
    return Conversation(
        conversation_id=value.id,
        user_id=value.user_id,
        title=value.title,
        metadata=value.metadata.model_dump(mode="json"),
        created_at=iso(value.created_at),
        updated_at=iso(value.created_at),
    )


def _owned_conversation(conversation_id: UUID, user_id: str):
    conversation = get_conversation_repo().get_conversation(conversation_id)
    if conversation is None or conversation.user_id != user_id:
        raise not_found("Conversation")
    return conversation


def _message_metadata(message) -> dict:
    metadata = dict(message.metadata or {})
    if message.role == ROLE_ASSISTANT:
        roundtrip = get_conversation_repo().get_roundtrip(message.roundtrip_id) if message.roundtrip_id else None
        if roundtrip is not None:
            if roundtrip.model_provider and not metadata.get("provider"):
                metadata["provider"] = roundtrip.model_provider
            if roundtrip.model and not metadata.get("model"):
                metadata["model"] = roundtrip.model
        usage = build_llm_usage_payload(fetch_llm_trace_for_roundtrip(str(message.roundtrip_id)))
        if usage:
            metadata["usage"] = usage.get("summary", {})
            calls = usage.get("calls", [])
            if calls and isinstance(calls[-1], dict) and calls[-1].get("model"):
                metadata.setdefault("model", calls[-1]["model"])
    return metadata


@router.get("", response_model=Page[Conversation], summary="List user conversations", description="Lists conversations owned by the authenticated user using cursor pagination.")
def list_conversations(
    page: Annotated[PaginationParams, Depends(pagination)],
    user_id: Annotated[str, Depends(get_current_user_id)],
) -> Page[Conversation]:
    items = get_conversation_repo().list_conversations(user_id, limit=page.limit + 1)
    return Page[Conversation](**page_result(items, page.limit, _to_conversation))

@router.post("", response_model=Conversation, status_code=HTTPStatus.CREATED, summary="Create conversation", description="Creates a conversation owned by the authenticated user.")
def create_conversation(request: ConversationCreate, user_id: Annotated[str, Depends(get_current_user_id)]) -> Conversation:
    metadata = ConversationMetadata.model_validate({key: value for key, value in request.metadata.items() if key in ConversationMetadata.model_fields})
    get_user_profile_repo().ensure_profile(user_id)
    return _to_conversation(get_conversation_repo().create_conversation(user_id, metadata))

@router.get("/{conversation_id}", response_model=Conversation, summary="Get conversation", description="Gets a conversation owned by the authenticated user.")
def get_conversation(conversation_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> Conversation:
    return _to_conversation(_owned_conversation(conversation_id, user_id))

@router.patch("/{conversation_id}", response_model=Conversation, summary="Update conversation", description="Updates metadata for a conversation owned by the authenticated user.")
def update_conversation(conversation_id: UUID, request: ConversationUpdate, user_id: Annotated[str, Depends(get_current_user_id)]) -> Conversation:
    conversation = _owned_conversation(conversation_id, user_id)
    repo = get_conversation_repo()
    if request.title is not None:
        repo.set_conversation_title(str(conversation_id), request.title)
    refreshed = repo.get_conversation(conversation_id)
    if refreshed is None:
        raise not_found("Conversation")
    return _to_conversation(refreshed)

@router.delete("/{conversation_id}", status_code=HTTPStatus.NO_CONTENT, summary="Delete conversation", description="Deletes a conversation owned by the authenticated user.")
def delete_conversation(conversation_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> None:
    if not get_conversation_repo().delete_conversation(str(conversation_id), user_id):
        raise not_found("Conversation")

@router.get("/{conversation_id}/messages", response_model=Page[Message], summary="List visible messages", description="Lists visible messages owned by the authenticated user using opaque before/after cursors.")
def list_messages(
    conversation_id: UUID,
    page: Annotated[PaginationParams, Depends(pagination)],
    user_id: Annotated[str, Depends(get_current_user_id)],
) -> Page[Message]:
    _owned_conversation(conversation_id, user_id)
    messages = get_conversation_repo().list_messages_for_conversation(conversation_id, include_internal=False, exclude_subagents=True)
    items = [
        Message(
            message_id=message.id,
            roundtrip_id=message.roundtrip_id,
            conversation_id=conversation_id,
            role=message.role,
            content=message.content,
            created_at=iso(message.created_at),
            metadata=_message_metadata(message),
            payload=message.payload if message.role == ROLE_ASSISTANT else {},
        )
        for message in messages
    ]
    return Page[Message](**page_result(items, page.limit, lambda item: item))

@router.get("/{conversation_id}/model-config", response_model=ModelConfig, summary="Get model configuration")
def get_model_config(conversation_id: UUID, user_id: Annotated[str, Depends(get_current_user_id)]) -> ModelConfig:
    _owned_conversation(conversation_id, user_id)
    repo = get_conversation_model_config_repo()
    selection = repo.resolve(conversation_id)
    return ModelConfig(
        provider=selection.provider,
        model=selection.model,
        inherited=repo.get_override(conversation_id) is None,
    )

@router.put("/{conversation_id}/model-config", response_model=ModelConfig, summary="Update model configuration")
def update_model_config(conversation_id: UUID, request: ModelConfig, user_id: Annotated[str, Depends(get_current_user_id)]) -> ModelConfig:
    _owned_conversation(conversation_id, user_id)
    repo = get_conversation_model_config_repo()
    if request.provider and request.model:
        repo.set_override(conversation_id, request.provider, request.model)
    elif request.provider is None and request.model is None:
        repo.clear_override(conversation_id)
    else:
        raise ValueError("provider and model must be supplied together")
    return get_model_config(conversation_id, user_id)


def page_result(items, limit: int, mapper):
    has_more = len(items) > limit
    return {"items": [mapper(item) for item in items[:limit]], "next_cursor": None, "previous_cursor": None, "has_more": has_more}
