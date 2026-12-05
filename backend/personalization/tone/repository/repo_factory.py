from functools import lru_cache

from personalization.tone.repository.tone_repository import ToneRepository


@lru_cache(maxsize=1)
def get_tone_repo() -> ToneRepository:
    return ToneRepository()
