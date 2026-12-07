from typing import Any

from pydantic import BaseModel, Field, model_validator
from personalization.tone.models import TonePreferences


class UserProfile(BaseModel):
    user_id: str
    conversation_count: int = 0
    display_name: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    preferences: dict[str, Any] = Field(default_factory=dict)
    tone: TonePreferences | None = None
    default_model_provider: str | None = None
    default_model: str | None = None


class UserProfileUpdate(BaseModel):
    display_name: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    preferences: dict[str, Any] | None = None
    default_model_provider: str | None = None
    default_model: str | None = None

    @model_validator(mode="after")
    def validate_model_pair(self) -> "UserProfileUpdate":
        supplied = {"default_model_provider", "default_model"} & self.model_fields_set
        if supplied and supplied != {"default_model_provider", "default_model"}:
            raise ValueError("default_model_provider and default_model must be supplied together")
        return self
