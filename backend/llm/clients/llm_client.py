import base64
from time import perf_counter
from typing import Optional, Sequence

from openai import OpenAI

from common.config import UTF8_ENCODING
from common.config import CONTENT_KEY, ROLE_KEY, ROLE_SYSTEM, ROLE_USER
from llm.clients.tool_response_parser import parse_tool_args
from llm.conversation_model_config import DEFAULT_MINI_MODEL, OPENAI_PROVIDER
from llm.models.tool_call import ToolCall, ToolCallResult
from llm.usage import record_llm_call
from agent_runtime.context import current_agent_state

CAPTION_MAX_TOKENS = 200

# mostly used for embeddings still
def get_openai_client() -> OpenAI:
    return OpenAI()

# used for the rest of our requests
def get_llm_client(default_model: str = DEFAULT_MINI_MODEL) -> "LlmClient":
    return LlmClient(default_model=default_model)


# This is mostly for when we want to utilize our own LLM client
# We can probably expand on this client to be able to handle a bunch of different models not just openai models
class LlmClient:
    def __init__(self, client: Optional[OpenAI] = None, default_model: str = DEFAULT_MINI_MODEL):
        self.client = client or get_openai_client()
        self.default_model = default_model

    def call_with_tools(
        self,
        system_prompt: str,
        messages: list[dict],
        tools: Sequence[dict],
        model: Optional[str] = None,
        temperature: float | None = None,
        provider: Optional[str] = None,
        conversation_id: str | None = None,
        roundtrip_id: str | None = None,
        user_id: str | None = None,
        agent: str = "utility",
        stage: str = "tool_calling",
        callsite: str = "llm_client.call_with_tools",
    ) -> ToolCallResult:
        resolved_model = model or self.default_model
        started_at = perf_counter()
        resp = self.client.chat.completions.create(
            model=resolved_model,
            messages=[
                {ROLE_KEY: ROLE_SYSTEM, CONTENT_KEY: system_prompt},
                *messages,
            ],
            tools=list(tools),
            **({"temperature": temperature} if temperature is not None else {}),
        )
        latency_ms = int((perf_counter() - started_at) * 1000)
        active_state = current_agent_state.get()
        active_conversation_id = conversation_id or (
            active_state.execution_context.conversation_id if active_state is not None else None
        )
        active_roundtrip_id = roundtrip_id or (
            active_state.execution_context.roundtrip_id if active_state is not None else None
        )
        active_roundtrip_id = str(active_roundtrip_id) if active_roundtrip_id is not None else None
        active_user_id = user_id or (
            active_state.execution_context.user_profile.user_id if active_state is not None else None
        )
        record_llm_call(
            raw_response=resp,
            model_name=resolved_model,
            provider=provider or OPENAI_PROVIDER,
            conversation_id=active_conversation_id,
            roundtrip_id=active_roundtrip_id,
            user_id=active_user_id,
            agent=agent,
            stage=stage,
            callsite=callsite,
            metadata={"tool_count": len(tools)},
            latency_ms=latency_ms,
            input_object={
                "messages": [
                    {ROLE_KEY: ROLE_SYSTEM, CONTENT_KEY: system_prompt},
                    *messages,
                ],
                "tools": list(tools),
                "temperature": temperature,
            },
            output_object={
                "raw_message": getattr(resp.choices[0], "message", None),
            },
        )

        msg = resp.choices[0].message
        tcs = getattr(msg, "tool_calls", None) or []
        tool_calls: list[ToolCall] = []
        tool_calls_by_name: dict[str, list[ToolCall]] = {}
        for tc in tcs:
            name = tc.function.name
            args = parse_tool_args(tc.function.arguments)

            call = ToolCall(name=name, args=args)
            tool_calls.append(call)
            tool_calls_by_name.setdefault(name, []).append(call)

        return ToolCallResult(
            tool_calls=tool_calls,
            tool_calls_by_name=tool_calls_by_name,
            raw_message=msg,
        )

    def generate_caption_from_image_file(self, path: str) -> str:
        with open(path, "rb") as f:
            base64_image = base64.b64encode(f.read()).decode(UTF8_ENCODING)

        started_at = perf_counter()
        response = self.client.chat.completions.create(
            model=self.default_model,
            messages=[
                {
                    ROLE_KEY: ROLE_USER,
                    CONTENT_KEY: [
                        {
                            "type": "text",
                            "text": (
                                "Describe this image for semantic search. "
                                "Include details such as objects, colors, text, and context. Be specific yet concise."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                        },
                    ],
                }
            ],
            max_completion_tokens=CAPTION_MAX_TOKENS,
        )
        latency_ms = int((perf_counter() - started_at) * 1000)
        active_state = current_agent_state.get()
        active_conversation_id = active_state.execution_context.conversation_id if active_state is not None else None
        active_roundtrip_id = active_state.execution_context.roundtrip_id if active_state is not None else None
        active_roundtrip_id = str(active_roundtrip_id) if active_roundtrip_id is not None else None
        active_user_id = active_state.execution_context.user_profile.user_id if active_state is not None else None
        record_llm_call(
            raw_response=response,
            model_name=self.default_model,
            provider=OPENAI_PROVIDER,
            conversation_id=active_conversation_id,
            roundtrip_id=active_roundtrip_id,
            user_id=active_user_id,
            agent="utility",
            stage="image_caption",
            callsite="llm_client.generate_caption_from_image_file",
            metadata={"max_completion_tokens": CAPTION_MAX_TOKENS},
            latency_ms=latency_ms,
        )

        return response.choices[0].message.content
