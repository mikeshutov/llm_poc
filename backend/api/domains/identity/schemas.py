from typing import Any

from pydantic import BaseModel, Field
from personalization.tone.models import TonePreferences


class UserProfile(BaseModel):
    user_id: str
    display_name: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    preferences: dict[str, Any] = Field(default_factory=dict)
    tone: TonePreferences | None = None


class UserProfileUpdate(BaseModel):
    display_name: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    preferences: dict[str, Any] | None = None
