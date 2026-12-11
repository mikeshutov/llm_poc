from __future__ import annotations

import os
import re
from decimal import Decimal
from dataclasses import dataclass
from typing import ClassVar

from pydantic import BaseModel

OPENAI_PROVIDER = "openai"
ANTHROPIC_PROVIDER = "anthropic"
GOOGLE_PROVIDER = "google"
XAI_PROVIDER = "xai"
MISTRAL_PROVIDER = "mistral"
COHERE_PROVIDER = "cohere"
DEEPSEEK_PROVIDER = "deepseek"
MAIN_AGENT_MODEL_SCOPE = "main_agent"
PROFILE_AGENT_MODEL_SCOPE = "profile_agent"
SHARED_MODEL_SCOPE = "shared"
PLANNER_STAGE = "planner"
SYNTHESIS_STAGE = "synthesis"
EVALUATOR_STAGE = "evaluator"


def _configured_model(environment_variable: str, default: str) -> str:
    return os.getenv(environment_variable, "").strip() or default


DEFAULT_MINI_MODEL = "gpt-5.6-luna"
DEFAULT_MODEL_PROVIDER = _configured_model("LLM_PROVIDER", OPENAI_PROVIDER)
DEFAULT_MODEL = _configured_model("LLM_MODEL", DEFAULT_MINI_MODEL)


class ModelPricing(BaseModel):
    input_price_per_million_tokens: Decimal
    output_price_per_million_tokens: Decimal
    cached_input_price_per_million_tokens: Decimal | None = None


class ModelSelection(BaseModel):
    provider: str
    model: str


@dataclass
class ConversationModelConfigEntry:
    conversation_id: object
    agent: str
    stage: str
    provider: str
    model: str
    created_at: str = ""
    updated_at: str = ""


class ConversationModelConfig(ModelSelection):
    SNAPSHOT_MODEL_SUFFIX_PATTERN: ClassVar[re.Pattern[str]] = re.compile(r"^(?P<base>.+)-\d{4}-\d{2}-\d{2}$")
    PROVIDER_DISPLAY_NAMES: ClassVar[dict[str, str]] = {
        OPENAI_PROVIDER: "OpenAI",
        ANTHROPIC_PROVIDER: "Anthropic",
        GOOGLE_PROVIDER: "Google",
        XAI_PROVIDER: "xAI",
        MISTRAL_PROVIDER: "Mistral",
        COHERE_PROVIDER: "Cohere",
        DEEPSEEK_PROVIDER: "DeepSeek",
    }
    MODEL_PRICING_REGISTRY: ClassVar[dict[str, dict[str, ModelPricing]]] = {
        OPENAI_PROVIDER: {
            "gpt-6-astra": ModelPricing(input_price_per_million_tokens=Decimal("5.00"), cached_input_price_per_million_tokens=Decimal("0.50"), output_price_per_million_tokens=Decimal("25.00")),
            "gpt-6.1-sol": ModelPricing(input_price_per_million_tokens=Decimal("1.00"), cached_input_price_per_million_tokens=Decimal("0.05"), output_price_per_million_tokens=Decimal("5.00")),
            "gpt-5.6-cyber": ModelPricing(input_price_per_million_tokens=Decimal("12.50"), cached_input_price_per_million_tokens=Decimal("1.25"), output_price_per_million_tokens=Decimal("75.00")),
            "gpt-5.6": ModelPricing(input_price_per_million_tokens=Decimal("4.00"), cached_input_price_per_million_tokens=Decimal("0.40"), output_price_per_million_tokens=Decimal("20.00")),
            "gpt-5.6-sol": ModelPricing(input_price_per_million_tokens=Decimal("4.00"), cached_input_price_per_million_tokens=Decimal("0.40"), output_price_per_million_tokens=Decimal("20.00")),
            "gpt-5.6-terra": ModelPricing(input_price_per_million_tokens=Decimal("2.00"), cached_input_price_per_million_tokens=Decimal("0.20"), output_price_per_million_tokens=Decimal("12.00")),
            "gpt-5.6-luna": ModelPricing(input_price_per_million_tokens=Decimal("0.20"), cached_input_price_per_million_tokens=Decimal("0.02"), output_price_per_million_tokens=Decimal("1.20")),
            "gpt-6-luna": ModelPricing(input_price_per_million_tokens=Decimal("0.10"), cached_input_price_per_million_tokens=Decimal("0.01"), output_price_per_million_tokens=Decimal("0.50")),
            "o3": ModelPricing(input_price_per_million_tokens=Decimal("2.00"), output_price_per_million_tokens=Decimal("8.00")),
            "o3-pro": ModelPricing(input_price_per_million_tokens=Decimal("20.00"), output_price_per_million_tokens=Decimal("80.00")),
            "o3-mini": ModelPricing(input_price_per_million_tokens=Decimal("1.10"), output_price_per_million_tokens=Decimal("4.40")),
            "o4-mini": ModelPricing(input_price_per_million_tokens=Decimal("1.10"), output_price_per_million_tokens=Decimal("4.40")),
            "o1": ModelPricing(input_price_per_million_tokens=Decimal("15.00"), output_price_per_million_tokens=Decimal("60.00")),
            "o1-pro": ModelPricing(input_price_per_million_tokens=Decimal("150.00"), output_price_per_million_tokens=Decimal("600.00")),
        },
        ANTHROPIC_PROVIDER: {
            "claude-sonnet-4-6": ModelPricing(input_price_per_million_tokens=Decimal("3.00"), cached_input_price_per_million_tokens=Decimal("0.30"), output_price_per_million_tokens=Decimal("15.00")),
            "claude-opus-4-6": ModelPricing(input_price_per_million_tokens=Decimal("5.00"), cached_input_price_per_million_tokens=Decimal("0.50"), output_price_per_million_tokens=Decimal("25.00")),
            "claude-haiku-4-5": ModelPricing(input_price_per_million_tokens=Decimal("1.00"), output_price_per_million_tokens=Decimal("5.00")),
            "claude-sonnet-5": ModelPricing(input_price_per_million_tokens=Decimal("2.00"), output_price_per_million_tokens=Decimal("10.00")),
            "claude-opus-4-8": ModelPricing(input_price_per_million_tokens=Decimal("5.00"), output_price_per_million_tokens=Decimal("25.00")),
            "claude-fable-5": ModelPricing(input_price_per_million_tokens=Decimal("10.00"), output_price_per_million_tokens=Decimal("50.00")),
        },
        GOOGLE_PROVIDER: {
            "gemini-4-argon": ModelPricing(input_price_per_million_tokens=Decimal("4.00"), cached_input_price_per_million_tokens=Decimal("0.20"), output_price_per_million_tokens=Decimal("20.00")),
            "gemini-3.8-flash": ModelPricing(input_price_per_million_tokens=Decimal("0.75"), cached_input_price_per_million_tokens=Decimal("0.075"), output_price_per_million_tokens=Decimal("3.75")),
            "gemini-3.5-flash": ModelPricing(input_price_per_million_tokens=Decimal("1.50"), output_price_per_million_tokens=Decimal("9.00")),
            "gemini-3.5-flash-lite": ModelPricing(input_price_per_million_tokens=Decimal("0.30"), output_price_per_million_tokens=Decimal("2.50")),
        },
        XAI_PROVIDER: {
            "grok-4.6": ModelPricing(input_price_per_million_tokens=Decimal("2.00"), cached_input_price_per_million_tokens=Decimal("0.50"), output_price_per_million_tokens=Decimal("6.00")),
            "grok-4.3": ModelPricing(input_price_per_million_tokens=Decimal("1.25"), cached_input_price_per_million_tokens=Decimal("0.20"), output_price_per_million_tokens=Decimal("2.50")),
            "grok-4.20": ModelPricing(input_price_per_million_tokens=Decimal("1.25"), output_price_per_million_tokens=Decimal("2.50")),
            "grok-4.5": ModelPricing(input_price_per_million_tokens=Decimal("2.00"), output_price_per_million_tokens=Decimal("6.00")),
        },
        MISTRAL_PROVIDER: {
            "mistral-small-4": ModelPricing(input_price_per_million_tokens=Decimal("0.15"), cached_input_price_per_million_tokens=Decimal("0.015"), output_price_per_million_tokens=Decimal("0.60")),
            "mistral-large-4": ModelPricing(input_price_per_million_tokens=Decimal("0.70"), cached_input_price_per_million_tokens=Decimal("0.07"), output_price_per_million_tokens=Decimal("2.10")),
            "codestral": ModelPricing(input_price_per_million_tokens=Decimal("0.30"), cached_input_price_per_million_tokens=Decimal("0.03"), output_price_per_million_tokens=Decimal("0.90")),
            "mistral-small-latest": ModelPricing(input_price_per_million_tokens=Decimal("0.15"), output_price_per_million_tokens=Decimal("0.60")),
            "mistral-large-latest": ModelPricing(input_price_per_million_tokens=Decimal("0.50"), output_price_per_million_tokens=Decimal("1.50")),
            "mistral-medium-latest": ModelPricing(input_price_per_million_tokens=Decimal("1.50"), output_price_per_million_tokens=Decimal("7.50")),
        },
        COHERE_PROVIDER: {
            "command-a-03-2025": ModelPricing(input_price_per_million_tokens=Decimal("2.50"), output_price_per_million_tokens=Decimal("10.00")),
            "command-a-plus-05-2026": ModelPricing(input_price_per_million_tokens=Decimal("2.50"), output_price_per_million_tokens=Decimal("10.00")),
        },
        DEEPSEEK_PROVIDER: {
            "deepseek-flash": ModelPricing(input_price_per_million_tokens=Decimal("0.30"), cached_input_price_per_million_tokens=Decimal("0.006"), output_price_per_million_tokens=Decimal("1.20")),
            "deepseek-v4-flash": ModelPricing(input_price_per_million_tokens=Decimal("0.14"), output_price_per_million_tokens=Decimal("0.28")),
            "deepseek-v4-pro": ModelPricing(input_price_per_million_tokens=Decimal("0.435"), output_price_per_million_tokens=Decimal("0.87")),
        },
    }

    @classmethod
    def build_default(cls) -> ConversationModelConfig:
        return cls(provider=DEFAULT_MODEL_PROVIDER, model=DEFAULT_MODEL)

    @classmethod
    def default_model(cls) -> str:
        return DEFAULT_MODEL

    @classmethod
    def default_main_agent_planner_model(cls) -> str:
        return DEFAULT_MODEL

    @property
    def main_agent(self) -> ConversationModelConfig:
        return self

    @property
    def profile_agent(self) -> ConversationModelConfig:
        return self

    @property
    def shared(self) -> ConversationModelConfig:
        return self

    @property
    def planner(self) -> ConversationModelConfig:
        return self

    @property
    def synthesis(self) -> ConversationModelConfig:
        return self

    @property
    def evaluator(self) -> ConversationModelConfig:
        return self

    def set_value(self, _agent: str, _stage: str, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model

    def resolve(self, *_args, **_kwargs) -> str:
        return self.model

    def resolve_provider(self, *_args, **_kwargs) -> str:
        return self.provider

    def resolve_selection(self, *_args, **_kwargs) -> ModelSelection:
        return ModelSelection(provider=self.provider, model=self.model)

    @classmethod
    def provider_display_name(cls, provider: str) -> str:
        return cls.PROVIDER_DISPLAY_NAMES.get(provider, provider)

    @classmethod
    def normalize_model_pricing_key(cls, model_name: str) -> str:
        match = cls.SNAPSHOT_MODEL_SUFFIX_PATTERN.match(model_name.strip())
        return match.group("base") if match else model_name.strip()

    @classmethod
    def resolve_model_pricing(cls, provider: str, model_name: str | None = None) -> ModelPricing:
        if model_name is None:
            model_name = provider
            provider = OPENAI_PROVIDER
        registry = cls.MODEL_PRICING_REGISTRY.get(provider, {})
        pricing = registry.get(model_name) or registry.get(cls.normalize_model_pricing_key(model_name))
        if pricing is None:
            raise KeyError(f"Unsupported model pricing key: {provider}.{model_name}")
        return pricing

    @classmethod
    def model_names_by_provider(cls) -> dict[str, list[str]]:
        return {provider: sorted(models) for provider, models in cls.MODEL_PRICING_REGISTRY.items()}

    def resolve_pricing(self, *_args, **_kwargs) -> ModelPricing:
        return self.resolve_model_pricing(self.provider, self.model)
