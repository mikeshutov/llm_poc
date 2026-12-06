from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class AgentConfiguration(BaseModel):
    agent_type: Literal["system", "user"] = "user"
    execution_strategy: Literal["planner_executor_evaluator", "react", "direct_return"] = "planner_executor_evaluator"
    allowed_categories: list[str] = Field(default_factory=list)
    planner_instruction: str = "Respond helpfully to the user."
    max_turns: int = Field(default=20, ge=1)
    is_active: bool = True


class Agent(BaseModel):
    agent_id: UUID
    name: str
    description: str | None = None
    configuration: AgentConfiguration = Field(default_factory=AgentConfiguration)


class AgentCreate(BaseModel):
    name: str = Field(min_length=1)
    description: str | None = None
    configuration: AgentConfiguration = Field(default_factory=AgentConfiguration)


class AgentUpdate(AgentCreate):
    pass
