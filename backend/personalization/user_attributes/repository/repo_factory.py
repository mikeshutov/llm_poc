from functools import lru_cache

from personalization.user_attributes.repository.user_attribute_repository import UserAttributeRepository


@lru_cache(maxsize=1)
def get_user_attribute_repo() -> UserAttributeRepository:
    return UserAttributeRepository()
