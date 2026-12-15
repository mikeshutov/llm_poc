from collections.abc import Iterable

from capabilities.registry.models.skill import Skill, SkillDefinition
from capabilities.registry.repository.skill_repository import SkillRepository
from capabilities.skills.catalog import SKILL_CATALOG


def seed_skills(
    definitions: Iterable[SkillDefinition] = SKILL_CATALOG,
) -> list[Skill]:
    return SkillRepository().sync(definitions)
