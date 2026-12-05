from uuid import UUID
from fastapi import APIRouter, Depends
from api.dependencies import get_current_user_id
from api.schemas.domains import Agent, AgentCreate, AgentUpdate
from api.stubs import not_implemented

router = APIRouter(prefix="/api/v1/agents", tags=["Agents"], dependencies=[Depends(get_current_user_id)])

@router.get("", response_model=list[Agent], summary="List available agents")
def list_agents() -> None: not_implemented("Agent listing")

@router.get("/{agent_id}", response_model=Agent, summary="Get agent details")
def get_agent(agent_id: UUID) -> None: not_implemented("Agent retrieval")

@router.post("", response_model=Agent, status_code=201, summary="Create a user agent")
def create_agent(request: AgentCreate) -> None: not_implemented("Agent creation")

@router.patch("/{agent_id}", response_model=Agent, summary="Update a user agent")
def update_agent(agent_id: UUID, request: AgentUpdate) -> None: not_implemented("Agent update")

@router.delete("/{agent_id}", status_code=204, summary="Delete a user agent")
def delete_agent(agent_id: UUID) -> None: not_implemented("Agent deletion")
