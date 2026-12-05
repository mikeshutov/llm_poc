from functools import lru_cache

from personalization.profile.repository.user_profile_repository import UserProfileRepository


@lru_cache(maxsize=1)
def get_user_profile_repo() -> UserProfileRepository:
    return UserProfileRepository()
