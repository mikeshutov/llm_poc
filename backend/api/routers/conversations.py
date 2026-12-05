from typing import Annotated
from http import HTTPStatus
from uuid import UUID
from fastapi import APIRouter, Depends, Query
from api.dependencies import get_current_user_id
from api.schemas.common import Page, PaginationParams
from api.schemas.domains import Conversation, ConversationCreate, ConversationUpdate, Message, ModelConfig
from api.common.exceptions import not_implemented

router = APIRouter(prefix="/api/v1/conversations", tags=["Conversations"], dependencies=[Depends(get_current_user_id)])

def pagination(limit: int = Query(10, ge=1, le=100), before: str | None = None, after: str | None = None) -> PaginationParams:
    return PaginationParams(limit=limit, before=before, after=after)

@router.get("", response_model=Page[Conversation], summary="List user conversations", description="Lists conversations owned by the authenticated user using cursor pagination.")
def list_conversations(page: Annotated[PaginationParams, Depends(pagination)]) -> None:
    not_implemented("Conversation listing")

@router.post("", response_model=Conversation, status_code=HTTPStatus.CREATED, summary="Create conversation", description="Creates a conversation owned by the authenticated user.")
def create_conversation(request: ConversationCreate) -> None:
    not_implemented("Conversation creation")

@router.get("/{conversation_id}", response_model=Conversation, summary="Get conversation", description="Gets a conversation owned by the authenticated user.")
def get_conversation(conversation_id: UUID) -> None:
    not_implemented("Conversation retrieval")

@router.patch("/{conversation_id}", response_model=Conversation, summary="Update conversation", description="Updates metadata for a conversation owned by the authenticated user.")
def update_conversation(conversation_id: UUID, request: ConversationUpdate) -> None:
    not_implemented("Conversation update")

@router.delete("/{conversation_id}", status_code=HTTPStatus.NO_CONTENT, summary="Delete conversation", description="Deletes a conversation owned by the authenticated user.")
def delete_conversation(conversation_id: UUID) -> None:
    not_implemented("Conversation deletion")

@router.get("/{conversation_id}/messages", response_model=Page[Message], summary="List visible messages", description="Lists visible messages owned by the authenticated user using opaque before/after cursors.")
def list_messages(conversation_id: UUID, page: Annotated[PaginationParams, Depends(pagination)]) -> None:
    not_implemented("Message listing")

@router.get("/{conversation_id}/model-config", response_model=ModelConfig, summary="Get model configuration")
def get_model_config(conversation_id: UUID) -> None:
    not_implemented("Model configuration retrieval")

@router.put("/{conversation_id}/model-config", response_model=ModelConfig, summary="Update model configuration")
def update_model_config(conversation_id: UUID, request: ModelConfig) -> None:
    not_implemented("Model configuration update")
