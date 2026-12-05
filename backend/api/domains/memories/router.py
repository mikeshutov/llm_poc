from typing import Annotated
from uuid import UUID
from fastapi import APIRouter, Depends, Query
from api.dependencies import get_current_user_id
from api.schemas.common import Page, PaginationParams
from api.domains.memories.schemas import Memory
from api.services import not_found
from conversation.repository.repo_factory import get_conversation_repo

router = APIRouter(prefix="/api/v1/memories", tags=["Memories"], dependencies=[Depends(get_current_user_id)])

def pagination(limit: int = Query(10, ge=1, le=100), before: str | None = None, after: str | None = None) -> PaginationParams:
    return PaginationParams(limit=limit, before=before, after=after)

@router.get("", response_model=Page[Memory], summary="Search conversation memories", description="Searches memories owned by the authenticated user with cursor pagination.")
def list_memories(
    page: Annotated[PaginationParams, Depends(pagination)],
    query: str | None = None,
    user_id: str = Depends(get_current_user_id),
) -> Page[Memory]:
    conversations = get_conversation_repo().list_conversations(user_id, limit=page.limit + 1)
    normalized_query = (query or "").strip().casefold()
    memories = [
        Memory(
            memory_id=conversation.id,
            content=conversation.summary or conversation.title or "",
            conversation_id=conversation.id,
            metadata={"title": conversation.title, "updated_at": conversation.created_at},
        )
        for conversation in conversations
        if (not normalized_query or normalized_query in (conversation.summary or "").casefold() or normalized_query in (conversation.title or "").casefold())
        and (conversation.summary or conversation.title)
    ]
    return Page[Memory](items=memories[:page.limit], has_more=len(memories) > page.limit)

@router.get("/{memory_id}", response_model=Memory, summary="Get memory details")
def get_memory(memory_id: UUID, user_id: str = Depends(get_current_user_id)) -> Memory:
    conversation = get_conversation_repo().get_conversation(memory_id)
    if conversation is None or conversation.user_id != user_id:
        raise not_found("Memory")
    return Memory(
        memory_id=conversation.id,
        content=conversation.summary or conversation.title or "",
        conversation_id=conversation.id,
        metadata={"title": conversation.title, "updated_at": conversation.created_at},
    )
