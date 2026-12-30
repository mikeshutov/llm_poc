from __future__ import annotations


import threading
import time
from unittest.mock import patch

import pytest


from agent_runtime.context import bind_agent_context
from agent_runtime.tool_manager import ToolManager
from capabilities.registry import global_registry
from common.http import HttpClientError
from requests.exceptions import Timeout
from capabilities.registry.global_registry import (
    register_agent_tools, GLOBAL_TOOL_REGISTRY, ToolRegistry, ToolRegistryError, UnknownToolError, register_default_tools,
)
from common.cache.policy import ToolCachePolicy
from capabilities.registry.models import RateLimitPolicy, Tool
from capabilities.retry.policy import RetryPolicy
from retrieval.evidence import EvidenceView, ToolResult
from capabilities.tools.profile import USER_MANAGEMENT_TOOL


def test_runtime_structured_tool_without_cache_policy_is_executable() -> None:
    registry = ToolRegistry(enable_cache=True)
    registry.register(USER_MANAGEMENT_TOOL)

    result = registry.call_tool(USER_MANAGEMENT_TOOL.name, {"task": "Remember that I like tea."})

    assert result.result["error"] == "User management is unavailable outside an active request."


def test_registry_rejects_overwriting_an_existing_tool(tool_factory) -> None:
    registry = ToolRegistry()
    original = tool_factory("shared", lambda args: "original")
    registry.register(original)
    registry.register(original)

    with pytest.raises(ToolRegistryError, match="already registered"):
        registry.register(tool_factory("shared", lambda args: "replacement"))

    assert registry.call_tool("shared") == "original"


def test_same_named_user_tools_are_isolated_and_cannot_replace_builtins(
    tool_factory,
    agent_state_factory,
) -> None:
    registry = ToolRegistry()
    registry.register(tool_factory("assistant", lambda args: "Alice"), user_id="alice")
    registry.register(tool_factory("assistant", lambda args: "Bob"), user_id="bob")
    registry.register(tool_factory("builtin", lambda args: "shared"))

    for owner, expected in [("alice", "Alice"), ("bob", "Bob")]:
        with bind_agent_context(agent_state_factory(user_id=owner)):
            assert registry.call_tool("assistant") == expected
            assert registry.call_tool("builtin") == "shared"

    with pytest.raises(ToolRegistryError, match="reserved"):
        registry.register(tool_factory("builtin", lambda args: "replacement"), user_id="alice")


def test_agent_registration_is_idempotent_and_preserves_other_users(
    user_agent_profile_factory,
    registered_tool_registry,
) -> None:
    registry = registered_tool_registry
    original = registry.get("coding")
    global_registry.register_default_tools()
    assert registry.get("coding") is original

    alice = user_agent_profile_factory(description="Alice's agent")
    bob = user_agent_profile_factory(description="Bob's agent")
    global_registry.register_agent_tools([alice], user_id="alice")
    alice_tool = registry.get("assistant", user_id="alice")
    global_registry.register_agent_tools([alice], user_id="alice")
    global_registry.register_agent_tools([bob], user_id="bob")

    assert registry.get("assistant", user_id="alice") is alice_tool
    assert registry.get("assistant", user_id="bob").description == "Bob's agent"
    with pytest.raises(ToolRegistryError, match="reserved"):
        global_registry.register_agent_tools([
            user_agent_profile_factory(name="coding"),
        ], user_id="alice")


def test_agent_availability_initializes_a_fresh_registry(
    agent_state_factory, agent_profile_factory, monkeypatch,
):
    registry = ToolRegistry()
    monkeypatch.setattr(global_registry, "GLOBAL_TOOL_REGISTRY", registry)
    monkeypatch.setattr(global_registry, "_REGISTERED_DEFAULTS", False)
    parent = agent_state_factory(profile=agent_profile_factory(name="coordinator"))

    from agent_runtime.tool_manager import ToolManager

    tools = ToolManager().get_eligible_agent_tools(parent)

    assert "document_writing" in {tool.name for tool in tools}
    assert {tool.name for tool in tools} == {
        profile.name for profile in global_registry.REGISTERED_AGENTS if profile.delegatable
    }
    assert registry.get("document_writing") in tools


def test_registration_and_discovery_do_not_create_executions(
    monkeypatch, main_state_factory, agent_state_factory, agent_profile_factory,
):
    parent = agent_state_factory()
    profile = agent_profile_factory(name="helper")

    def unexpected_execution(*args, **kwargs):
        pytest.fail("Registering or exposing a tool must not create an execution")

    monkeypatch.setattr(type(parent), "new", unexpected_execution)
    main = main_state_factory(agent_profiles=[profile])
    registered = GLOBAL_TOOL_REGISTRY.get(profile.name)

    assert isinstance(registered, global_registry.AgentTool)
    assert registered.agent_profile is profile
    assert "agent_profile" not in registered.model_dump()
    assert registered in ToolManager().get_eligible_agent_tools(parent)
    assert main.main_agent_state is None
    assert parent.substates == {}


def test_agent_availability_uses_only_the_current_users_registered_tools(
    agent_state_factory, user_agent_profile_factory, tool_factory,
):
    global_registry.register_agent_tools([user_agent_profile_factory(name="alice_helper")], user_id="alice")
    global_registry.register_agent_tools([user_agent_profile_factory(name="bob_helper")], user_id="bob")
    GLOBAL_TOOL_REGISTRY.register(tool_factory("ordinary_function", lambda args: None))

    from agent_runtime.tool_manager import ToolManager

    visible = {tool.name for tool in ToolManager().get_eligible_agent_tools(agent_state_factory(user_id="alice"))}

    assert "alice_helper" in visible
    assert "bob_helper" not in visible
    assert "ordinary_function" not in visible


def test_existing_agent_facade_works_after_registry_reinitialization(
    agent_state_factory, agent_profile_factory, monkeypatch,
):
    facade = global_registry.GLOBAL_TOOL_REGISTRY.get("delegate")
    parent = agent_state_factory(profile=agent_profile_factory(name="coordinator"))
    monkeypatch.setattr(global_registry, "GLOBAL_TOOL_REGISTRY", ToolRegistry())
    monkeypatch.setattr(global_registry, "_REGISTERED_DEFAULTS", False)
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: lambda state: state)

    with bind_agent_context(parent):
        result = facade.invoke({"task": "Research the question"})

    assert result.tool_name == "delegate"
    assert "error" not in result.result
    assert global_registry.GLOBAL_TOOL_REGISTRY.get("document_writing") is not None


@pytest.mark.parametrize("iteration", range(2))
def test_registered_tools_do_not_leak_between_tests(tool_factory, registered_tool_registry, iteration):
    with pytest.raises(UnknownToolError):
        registered_tool_registry.get("test_only_tool")

    registered_tool_registry.register(tool_factory("test_only_tool", lambda args: iteration))
    assert registered_tool_registry.call_tool("test_only_tool") == iteration


def test_tool_registry_serializes_calls_for_shared_rate_limit_key(tool_factory) -> None:
    registry = ToolRegistry()
    call_times: list[tuple[str, float]] = []
    lock = threading.Lock()

    def make_callback(name: str):
        def _callback(_tool_input):
            with lock:
                call_times.append((name, time.monotonic()))
            return {"name": name}

        return _callback

    policy = RateLimitPolicy(max_requests=1, window_seconds=0.05)
    registry.register(Tool(tool_factory("news_search", make_callback("news_search")), rate_limit_key="brave", rate_limit_policy=policy))
    registry.register(Tool(tool_factory("generic_web_search", make_callback("generic_web_search")), rate_limit_key="brave", rate_limit_policy=policy))

    thread_one = threading.Thread(target=registry.call_tool, args=("news_search", {}))
    thread_two = threading.Thread(target=registry.call_tool, args=("generic_web_search", {}))
    thread_one.start()
    thread_two.start()
    thread_one.join()
    thread_two.join()

    assert len(call_times) == 2
    assert abs(call_times[1][1] - call_times[0][1]) >= 0.045


@pytest.mark.parametrize("error", [
    pytest.param(Timeout("timed out"), id="timeout"),
    pytest.param(HttpClientError("HTTP 429 on https://example.com: rate limited"), id="http-429"),
    pytest.param(RuntimeError("HTTP 429 on https://api.search.brave.com/res/v1/web/search: rate limited"), id="wrapped-http-429"),
])
def test_tool_registry_retries_transient_errors_when_policy_allows(tool_factory, error) -> None:
    registry = ToolRegistry()
    attempts = 0

    def callback(_tool_input):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise error
        return {"ok": True}

    registry.register(
        Tool(
            tool_factory("retry_tool", callback),
            retry_policy=RetryPolicy(max_attempts=2, backoff_seconds=0.0),
        )
    )

    result = registry.call_tool("retry_tool", {})

    assert result == {"ok": True}
    assert attempts == 2


def test_tool_registry_cache_miss_invokes_tool_and_stores_result(cache_repository_factory, tool_factory) -> None:
    cache = cache_repository_factory()
    calls = 0

    def callback(_tool_input):
        nonlocal calls
        calls += 1
        return {"value": calls}

    registry = ToolRegistry(cache_repository=cache, enable_cache=True)
    registry.register(Tool(tool_factory("cache_tool", callback), cache_policy=ToolCachePolicy(60), version=2))

    result = registry.call_tool("cache_tool", {"query": "chicken"})

    assert result == {"value": 1}
    assert calls == 1
    assert cache.get_calls == 1
    assert cache.put_calls == 1


def test_tool_registry_cache_hit_skips_tool_invocation(cache_repository_factory, tool_factory) -> None:
    cache = cache_repository_factory()
    calls = 0

    def callback(_tool_input):
        nonlocal calls
        calls += 1
        return {"value": calls}

    registry = ToolRegistry(cache_repository=cache, enable_cache=True)
    registry.register(Tool(tool_factory("cache_tool", callback), cache_policy=ToolCachePolicy(60), version=2))

    first = registry.call_tool("cache_tool", {"query": "chicken"})
    second = registry.call_tool("cache_tool", {"query": "chicken"})

    assert first == {"value": 1}
    assert second == {"value": 1}
    assert calls == 1
    assert cache.get_calls == 2
    assert cache.put_calls == 1


def test_evidence_bearing_tool_results_are_not_cached(cache_repository_factory, tool_factory, evidence_factory) -> None:
    cache = cache_repository_factory()
    calls = 0
    evidence = evidence_factory(
        summary="A chicken soup recipe.",
        source="search_meals",
        type="meal_results",
        data={
            "item_id": "meal-1",
            "title": "Chicken soup",
        })

    def callback(_tool_input):
        nonlocal calls
        calls += 1
        return ToolResult(result={"name": "Chicken soup"}, evidence=[evidence])

    registry = ToolRegistry(cache_repository=cache, enable_cache=True)
    registry.register(Tool(tool_factory("search_meals", callback), cache_policy=ToolCachePolicy(60), version=2))

    first = registry.call_tool("search_meals", {"query": "chicken"})
    second = registry.call_tool("search_meals", {"query": "chicken"})

    assert isinstance(first, ToolResult)
    assert isinstance(second, ToolResult)
    assert first.evidence[0].data["title"] == "Chicken soup"
    assert second.evidence[0].data["title"] == "Chicken soup"
    assert calls == 2
    assert cache.put_calls == 0


def test_tool_registry_legacy_cache_payload_is_treated_as_miss(cache_repository_factory, tool_factory) -> None:
    cache = cache_repository_factory()
    calls = 0

    def callback(_tool_input):
        nonlocal calls
        calls += 1
        return ToolResult(result={"value": calls}, evidence=[])

    tool = Tool(tool_factory("cache_tool", callback), cache_policy=ToolCachePolicy(60), version=2)
    registry = ToolRegistry(cache_repository=cache, enable_cache=True)
    registry.register(tool)
    cache_key = cache.build_cache_key(
        tool_name=tool.name,
        tool_version=tool.version,
        tool_input={"query": "chicken"},
    )
    cache.entries[cache_key] = {"result": {"value": 0}, "evidence": []}

    result = registry.call_tool(tool.name, {"query": "chicken"})

    assert isinstance(result, ToolResult)
    assert result.result == {"value": 1}
    assert calls == 1


def test_tool_registry_malformed_cache_envelope_is_treated_as_miss(cache_repository_factory, tool_factory) -> None:
    cache = cache_repository_factory()
    calls = 0

    def callback(_tool_input):
        nonlocal calls
        calls += 1
        return {"value": calls}

    tool = Tool(tool_factory("cache_tool", callback), cache_policy=ToolCachePolicy(60), version=2)
    registry = ToolRegistry(cache_repository=cache, enable_cache=True)
    registry.register(tool)
    cache_key = cache.build_cache_key(
        tool_name=tool.name,
        tool_version=tool.version,
        tool_input={"query": "chicken"},
    )
    cache.entries[cache_key] = {
        "cache_payload_version": 1,
        "output_kind": "tool_result",
        "output": {"result": {"value": 0}, "evidence": ["invalid"]},
    }

    assert registry.call_tool(tool.name, {"query": "chicken"}) == {"value": 1}
    assert calls == 1


def test_tool_registry_cache_lookup_error_falls_back_to_tool(cache_repository_factory, tool_factory) -> None:
    cache = cache_repository_factory(fail_get=True)
    calls = 0

    def callback(_tool_input):
        nonlocal calls
        calls += 1
        return {"value": calls}

    registry = ToolRegistry(cache_repository=cache, enable_cache=True)
    registry.register(Tool(tool_factory("cache_tool", callback), cache_policy=ToolCachePolicy(60)))

    assert registry.call_tool("cache_tool", {"query": "chicken"}) == {"value": 1}
    assert calls == 1


def test_tool_registry_cache_store_error_does_not_fail_tool_request(cache_repository_factory, tool_factory) -> None:
    cache = cache_repository_factory(fail_put=True)
    calls = 0

    def callback(_tool_input):
        nonlocal calls
        calls += 1
        return {"value": calls}

    registry = ToolRegistry(cache_repository=cache, enable_cache=True)
    registry.register(Tool(tool_factory("cache_tool", callback), cache_policy=ToolCachePolicy(60)))

    assert registry.call_tool("cache_tool", {"query": "chicken"}) == {"value": 1}
    assert calls == 1


def test_user_specific_cache_isolated_by_user(cache_repository_factory, tool_factory, agent_state_factory) -> None:
    cache = cache_repository_factory()
    calls = 0

    def callback(_tool_input):
        nonlocal calls
        calls += 1
        return {"value": calls}

    registry = ToolRegistry(cache_repository=cache, enable_cache=True)
    registry.register(
        Tool(tool_factory("private_search", callback), cache_policy=ToolCachePolicy(60, is_user_specific=True))
    )

    with bind_agent_context(agent_state_factory(user_id="user-a")):
        first = registry.call_tool("private_search", {"query": "chicken"})
        second = registry.call_tool("private_search", {"query": "chicken"})
    with bind_agent_context(agent_state_factory(user_id="user-b")):
        third = registry.call_tool("private_search", {"query": "chicken"})

    assert first == {"value": 1}
    assert second == {"value": 1}
    assert third == {"value": 2}
    assert calls == 2
    assert cache.put_calls == 2


def test_shared_cache_does_not_cache_evidence_bearing_results(cache_repository_factory, tool_factory, agent_state_factory) -> None:
    cache = cache_repository_factory()
    calls = 0

    def callback(_tool_input):
        nonlocal calls
        calls += 1
        return ToolResult(evidence=[EvidenceView(summary=f"Result {calls}")])

    registry = ToolRegistry(cache_repository=cache, enable_cache=True)
    registry.register(Tool(tool_factory("shared_search", callback), cache_policy=ToolCachePolicy(60)))

    with bind_agent_context(agent_state_factory(user_id="user-a")):
        first = registry.call_tool("shared_search", {"query": "chicken"})
    with bind_agent_context(agent_state_factory(user_id="user-b")):
        second = registry.call_tool("shared_search", {"query": "chicken"})

    assert first.evidence
    assert second.evidence
    assert calls == 2
    assert cache.put_calls == 0


def test_user_specific_cache_bypasses_anonymous_requests(cache_repository_factory, tool_factory, agent_state_factory) -> None:
    cache = cache_repository_factory()
    calls = 0

    def callback(_tool_input):
        nonlocal calls
        calls += 1
        return {"value": calls}

    registry = ToolRegistry(cache_repository=cache, enable_cache=True)
    registry.register(
        Tool(tool_factory("private_search", callback), cache_policy=ToolCachePolicy(60, is_user_specific=True))
    )

    with bind_agent_context(agent_state_factory()):
        first = registry.call_tool("private_search", {"query": "chicken"})
        second = registry.call_tool("private_search", {"query": "chicken"})

    assert first == {"value": 1}
    assert second == {"value": 2}
    assert calls == 2
    assert cache.get_calls == 0
    assert cache.put_calls == 0


def test_agent_availability_initializes_a_fresh_registry(
    agent_state_factory, agent_profile_factory, monkeypatch,
):
    registry = ToolRegistry()
    monkeypatch.setattr(global_registry, "GLOBAL_TOOL_REGISTRY", registry)
    monkeypatch.setattr(global_registry, "_REGISTERED_DEFAULTS", False)
    parent = agent_state_factory(profile=agent_profile_factory(name="coordinator"))

    from agent_runtime.tool_manager import ToolManager

    tools = ToolManager().get_eligible_agent_tools(parent)

    assert "document_writing" in {tool.name for tool in tools}
    assert {tool.name for tool in tools} == {
        profile.name for profile in global_registry.REGISTERED_AGENTS if profile.delegatable
    }
    assert registry.get("document_writing") in tools


def test_existing_agent_facade_works_after_registry_reinitialization(
    agent_state_factory, agent_profile_factory, monkeypatch,
):
    facade = global_registry.GLOBAL_TOOL_REGISTRY.get("delegate")
    parent = agent_state_factory(profile=agent_profile_factory(name="coordinator"))
    monkeypatch.setattr(global_registry, "GLOBAL_TOOL_REGISTRY", ToolRegistry())
    monkeypatch.setattr(global_registry, "_REGISTERED_DEFAULTS", False)
    monkeypatch.setattr("agents.registry.agent_registry.get", lambda profile: lambda state: state)

    with bind_agent_context(parent):
        result = facade.invoke({"task": "Research the question"})

    assert result.tool_name == "delegate"
    assert "error" not in result.result
    assert global_registry.GLOBAL_TOOL_REGISTRY.get("document_writing") is not None


def test_cache_policy_controls_cacheability() -> None:
    assert ToolCachePolicy(60).is_cache_allowed_for_user(None) is True
    assert ToolCachePolicy(60, is_user_specific=True).is_cache_allowed_for_user("user-1") is True
    assert ToolCachePolicy(60, is_user_specific=True).is_cache_allowed_for_user(None) is False
    with pytest.raises(ValueError, match="cache_ttl_seconds must be positive"):
        ToolCachePolicy(0)


def test_global_registry_registers_runtime_add_checkpoint() -> None:
    register_default_tools()

    registered = GLOBAL_TOOL_REGISTRY.get("add_checkpoint")
    assert registered.name == "add_checkpoint"
    assert registered.version == 3
    for old_name in ("memory_state", "checkpoint_update"):
        with pytest.raises(UnknownToolError):
            GLOBAL_TOOL_REGISTRY.get(old_name)
