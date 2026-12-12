from functools import lru_cache

from conversation.repository.conversation_repository import ConversationRepository
from conversation.repository.message_repository import MessageRepository
from conversation.repository.roundtrip_feedback_repository import RoundtripFeedbackRepository


@lru_cache(maxsize=1)
def get_conversation_repo() -> ConversationRepository:
    return ConversationRepository()


@lru_cache(maxsize=1)
def get_message_repo() -> MessageRepository:
    return MessageRepository()


@lru_cache(maxsize=1)
def get_roundtrip_feedback_repo() -> RoundtripFeedbackRepository:
    return RoundtripFeedbackRepository()
