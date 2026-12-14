from capabilities.registry.repository.tool_registry_repository import ToolRegistryRepository
from capabilities.registry.repository.skill_repository import SkillRepository


def get_tool_registry_repo() -> ToolRegistryRepository:
    return ToolRegistryRepository()


def get_skill_repo() -> SkillRepository:
    return SkillRepository()

