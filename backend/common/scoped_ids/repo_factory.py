from functools import lru_cache

from common.scoped_ids.repository import ScopedIdRepository


@lru_cache(maxsize=1)
def get_scoped_id_repo() -> ScopedIdRepository:
    return ScopedIdRepository()
