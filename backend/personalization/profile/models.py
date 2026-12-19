from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from common.config import UTF8_ENCODING
from pydantic import BaseModel, Field, field_validator

from common.data import prune_empty_prompt_values
from personalization.tone.models import TonePreferences
from personalization.user_attributes.models.user_attribute_models import UserAttribute

ATTRIBUTE_PROMPT_EXCLUDED_FIELDS = {
    "attribute_embedding",
    "user_id",
    "confidence",
    "importance",
    "id",
    "group_key",
    "source",
    "is_active",
    "created_at",
    "updated_at",
}

ATTRIBUTE_PROMPT_MANAGEMENT_EXCLUDED_FIELDS = {
    "attribute_embedding",
    "user_id",
    "confidence",
    "importance",
}


class PromptGeoLocation(BaseModel):
    city: str | None = None
    region: str | None = None
    country: str | None = None


class PromptGeoMetadata(BaseModel):
    current_datetime: str
    current_weekday: str
    timezone: str
    location: PromptGeoLocation | None = None


class GeoLocation(BaseModel):
    city: str | None = None
    region: str | None = None
    country: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    timezone: str | None = None

    def to_prompt_model(self) -> PromptGeoLocation:
        return PromptGeoLocation(
            city=self.city,
            region=self.region,
            country=self.country,
        )


class GeoMetadata(BaseModel):
    current_datetime: str
    current_weekday: str
    timezone: str
    location: GeoLocation | None = None

    def to_prompt_model(self) -> PromptGeoMetadata:
        return PromptGeoMetadata(
            current_datetime=self.current_datetime,
            current_weekday=self.current_weekday,
            timezone=self.timezone,
            location=None if self.location is None else self.location.to_prompt_model(),
        )


def build_geometadata(
    *,
    timezone: str | None = "America/Toronto",
    location: GeoLocation | None = None,
) -> GeoMetadata:
    resolved_timezone = (timezone or "").strip()
    if not resolved_timezone and location is not None:
        resolved_timezone = (location.timezone or "").strip()
    if not resolved_timezone:
        resolved_timezone = "America/Toronto"

    now = datetime.now(ZoneInfo(resolved_timezone))
    return GeoMetadata(
        current_datetime=now.isoformat(),
        current_weekday=now.strftime("%A"),
        timezone=resolved_timezone,
        location=location,
    )


class UserAttributesSection(BaseModel):
    attributes: list[UserAttribute] = Field(default_factory=list)

    @field_validator("attributes", mode="before")
    @classmethod
    def _coerce_attributes(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value

        coerced: list[Any] = []
        for item in value:
            if isinstance(item, UserAttribute):
                coerced.append(item)
                continue
            if is_dataclass(item):
                coerced.append(asdict(item))
                continue
            coerced.append(item)
        return coerced

    def to_prompt_dict(self, *, include_management_fields: bool = False) -> dict[str, Any]:
        excluded_fields = (
            ATTRIBUTE_PROMPT_MANAGEMENT_EXCLUDED_FIELDS
            if include_management_fields
            else ATTRIBUTE_PROMPT_EXCLUDED_FIELDS
        )
        return prune_empty_prompt_values(
            {
                "attributes": [
                    {
                        key: value
                        for key, value in asdict(attribute).items()
                        if key not in excluded_fields
                    }
                    for attribute in self.attributes
                ]
            }
        )

class UserProfile(BaseModel):
    user_id: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    display_name: str | None = None
    email: str | None = None
    default_model_provider: str | None = None
    default_model: str | None = None
    tone: TonePreferences | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None
    updated_at: str | None = None
    geometadata: GeoMetadata | None = None
    user_attributes: UserAttributesSection = Field(default_factory=UserAttributesSection)

    def to_prompt_dict(
        self,
        include_management_fields: bool = False,
        *,
        include_tone: bool = False,
    ) -> dict[str, Any]:
        return prune_empty_prompt_values(
            {
                "first_name": self.first_name,
                "last_name": self.last_name,
                "display_name": self.display_name,
                "email": self.email,
                "tone": None if not include_tone or self.tone is None else self.tone.model_dump(),
                "geometadata": None if self.geometadata is None else prune_empty_prompt_values(self.geometadata.to_prompt_model().model_dump()),
                "user_attributes": self.user_attributes.to_prompt_dict(
                    include_management_fields=include_management_fields,
                ),
            }
        )

    def to_prompt_markdown(
        self,
        *,
        include_management_fields: bool = False,
        include_tone: bool = False,
    ) -> str:
        """Render the profile using the canonical prompt template."""
        profile = self.to_prompt_dict(
            include_management_fields=include_management_fields,
            include_tone=include_tone,
        )
        labels = {
            "first_name": "First name",
            "last_name": "Last name",
            "display_name": "Display name",
            "email": "Email",
        }
        profile_fields = "\n".join(
            f"- {label}: {profile[name]}"
            for name, label in labels.items()
            if profile.get(name)
        )

        geometadata = profile.get("geometadata")
        geometadata_section = ""
        if isinstance(geometadata, dict):
            fields = "\n".join(
                f"- {label}: {geometadata[name]}"
                for name, label in (
                    ("current_datetime", "Current datetime"),
                    ("current_weekday", "Current weekday"),
                    ("timezone", "Timezone"),
                )
                if geometadata.get(name)
            )
            location = geometadata.get("location")
            location_fields = ""
            if isinstance(location, dict):
                location_fields = "\n".join(
                    f"- {label}: {location[name]}"
                    for name, label in (
                        ("city", "City"),
                        ("region", "Region"),
                        ("country", "Country"),
                    )
                    if location.get(name)
                )
            geometadata_section = "### Geometadata\n" + fields
            if location_fields:
                geometadata_section += "\n\n#### Location\n" + location_fields

        attributes = profile.get("user_attributes", {}).get("attributes", [])
        attributes_section = ""
        if isinstance(attributes, list) and attributes:
            attribute_lines = []
            for attribute in attributes:
                if not isinstance(attribute, dict):
                    continue
                fields = "; ".join(
                    f"{str(name).replace('_', ' ').title()}: {value}"
                    for name, value in attribute.items()
                    if value
                )
                if fields:
                    attribute_lines.append(f"- {fields}")
            if attribute_lines:
                attributes_section = "### User attributes\n" + "\n".join(attribute_lines)

        template = (Path(__file__).parent / "templates" / "user_profile.md").read_text(
            encoding=UTF8_ENCODING
        )
        return template.format(
            profile_fields=profile_fields,
            geometadata_section=geometadata_section,
            attributes_section=attributes_section,
        ).strip()

