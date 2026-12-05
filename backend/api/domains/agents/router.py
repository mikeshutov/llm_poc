from http import HTTPStatus
from uuid import UUID
from fastapi import APIRouter, Depends
from api.dependencies import get_current_user_id
from api.domains.agents.schemas import Agent, AgentConfiguration, AgentCreate, AgentModelConfig, AgentUpdate
from api.services import not_found
from agents.models.agent import AgentModelConfig as RepositoryAgentModelConfig
from agents.models.agent import AgentType
from agents.repository.repo_factory import get_agent_repo
from agent_runtime.models.agent_profile import AgentExecutionStrategy

router = APIRouter(prefix="/api/v1/agents", tags=["Agents"], dependencies=[Depends(get_current_user_id)])

def _to_agent(value) -> Agent:
    return Agent(
        agent_id=value.id,
        name=value.name,
        description=value.description,
        configuration=AgentConfiguration(
            agent_type=value.agent_type.value,
            execution_strategy=value.execution_strategy.value,
            allowed_categories=value.allowed_categories,
            planner_instruction=value.planner_instruction,
            max_turns=value.max_turns,
            is_active=value.is_active,
            model_configs=[AgentModelConfig.model_validate(config.model_dump()) for config in value.model_configs],
        ),
    )


@router.get("", response_model=list[Agent], summary="List available agents")
def list_agents(user_id: str = Depends(get_current_user_id)) -> list[Agent]:
    return [_to_agent(agent) for agent in get_agent_repo().list_for_user(user_id, is_active=None)]

@router.get("/{agent_id}", response_model=Agent, summary="Get agent details")
def get_agent(agent_id: UUID, user_id: str = Depends(get_current_user_id)) -> Agent:
    agent = next((item for item in get_agent_repo().list_for_user(user_id, is_active=None) if item.id == agent_id), None)
    if agent is None:
        raise not_found("Agent")
    return _to_agent(agent)

@router.post("", response_model=Agent, status_code=HTTPStatus.CREATED, summary="Create a user agent")
def create_agent(request: AgentCreate, user_id: str = Depends(get_current_user_id)) -> Agent:
    configuration = request.configuration
    strategy = AgentExecutionStrategy(configuration.execution_strategy)
    model_configs = [
        RepositoryAgentModelConfig.model_validate(value.model_dump())
        for value in configuration.model_configs
    ]
    agent = get_agent_repo().upsert(
        user_id=user_id,
        agent_type=AgentType.USER,
        name=request.name,
        description=request.description or "",
        planner_instruction=configuration.planner_instruction,
        execution_strategy=strategy,
        allowed_categories=configuration.allowed_categories,
        max_turns=configuration.max_turns,
        is_active=configuration.is_active,
        model_configs=model_configs,
        metadata={},
    )
    return _to_agent(agent)

@router.patch("/{agent_id}", response_model=Agent, summary="Update a user agent")
def update_agent(agent_id: UUID, request: AgentUpdate, user_id: str = Depends(get_current_user_id)) -> Agent:
    current = next((item for item in get_agent_repo().list_for_user(user_id, is_active=None) if item.id == agent_id), None)
    if current is None:
        raise not_found("Agent")
    configuration = request.configuration
    model_configs = [
        RepositoryAgentModelConfig.model_validate(value.model_dump())
        for value in configuration.model_configs
    ]
    updated = get_agent_repo().upsert(
        user_id=user_id,
        agent_type=AgentType.USER,
        name=request.name,
        description=request.description or "",
        planner_instruction=configuration.planner_instruction,
        execution_strategy=AgentExecutionStrategy(configuration.execution_strategy),
        allowed_categories=configuration.allowed_categories,
        max_turns=configuration.max_turns,
        is_active=configuration.is_active,
        model_configs=model_configs,
        metadata={},
    )
    return _to_agent(updated)

@router.delete("/{agent_id}", status_code=HTTPStatus.NO_CONTENT, summary="Delete a user agent")
def delete_agent(agent_id: UUID, user_id: str = Depends(get_current_user_id)) -> None:
    current = next((item for item in get_agent_repo().list_for_user(user_id, is_active=None) if item.id == agent_id), None)
    if current is None:
        raise not_found("Agent")
    if not get_agent_repo().set_active(user_id, current.name, is_active=False):
        raise not_found("Agent")
