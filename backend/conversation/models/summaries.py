from pydantic import BaseModel, field_validator


class ConversationSummaryResponse(BaseModel):
    conversation_summary: str = ""

    @field_validator("conversation_summary", mode="before")
    @classmethod
    def coerce_list_to_str(cls, value):
        if isinstance(value, list):
            return "\n".join(str(item) for item in value)
        return value
