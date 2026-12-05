from typing import Annotated
from uuid import UUID
from fastapi import APIRouter, Depends, Query
from api.dependencies import get_current_user_id
from api.schemas.common import Page, PaginationParams
from api.schemas.domains import Memory
from api.common.exceptions import not_implemented

router = APIRouter(prefix="/api/v1/memories", tags=["Memories"], dependencies=[Depends(get_current_user_id)])

def pagination(limit: int = Query(10, ge=1, le=100), before: str | None = None, after: str | None = None) -> PaginationParams:
    return PaginationParams(limit=limit, before=before, after=after)

@router.get("", response_model=Page[Memory], summary="Search conversation memories", description="Searches memories owned by the authenticated user with cursor pagination.")
def list_memories(page: Annotated[PaginationParams, Depends(pagination)], query: str | None = None) -> None:
    not_implemented("Memory search")

@router.get("/{memory_id}", response_model=Memory, summary="Get memory details")
def get_memory(memory_id: UUID) -> None: not_implemented("Memory retrieval")
