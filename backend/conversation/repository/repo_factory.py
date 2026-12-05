from functools import lru_cache

from conversation.repository.conversation_repository import ConversationRepository


@lru_cache(maxsize=1)
def get_conversation_repo() -> ConversationRepository:
    return ConversationRepository()
