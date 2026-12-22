from dataclasses import asdict
import json

import pytest

from agent_runtime.execution.message_history import _model_facing_tool_result
from agent_runtime.models.agent_checkpoint import AgentToolResult
from agent_runtime.models.orchestrator_payload import OrchestratorPayload
from agent_runtime.tool_payload import serialize_tool_payload
from retrieval.evidence import ToolResult
from agent_runtime.context import bind_agent_context
from capabilities.tools.workspace.checkpoint import add_checkpoint
from tests.fixtures.evidence import selected_evidence


def test_checkpoint_metadata_survives_persistence_and_prompt_projection(
    checkpoint_state_factory, conversation_repository_factory, conversation_tool_exchange_factory,
    message_tool_repository_factory, plan_step_factory, evidence_factory,
):
    state = checkpoint_state_factory()
    sources = [evidence_factory(id=f"source-{index}") for index in range(9)]
    state.direct_tool_results = [ToolResult(tool_name="web_search", evidence=sources)]
    with bind_agent_context(state):
        result = add_checkpoint.invoke({
            "relevant_evidence": selected_evidence(*(item.id for item in sources[:7])),
        })

    call, message = conversation_tool_exchange_factory(
        tool="add_checkpoint", result_overrides={"created_at": "2026-11-28T00:00:00Z"},
    )
    repository, cursor = conversation_repository_factory()
    cursor.fetchone.side_effect = [asdict(call), asdict(message)]
    tools = message_tool_repository_factory(repository=repository)
    step = plan_step_factory(tool="add_checkpoint")
    result_id = tools.append_tool_call(message.roundtrip_id, None, step, output_payload=result)

    inserts = [args.args for args in cursor.execute.call_args_list if "INSERT INTO conversation_message" in args.args[0]]
    stored_payload = json.loads(json.dumps(inserts[-1][1][6].obj))
    assert stored_payload["output_payload"]["result"]["relevant_evidence_count"] == 7
    cursor.fetchall.return_value = [{**asdict(message), "payload": stored_payload}]
    restored = tools.list_tool_messages(
        type=tools.ListType.RESULTS,
        message_ids=[result_id],
    )[0]

    projected = _model_facing_tool_result(restored)["result"]
    assert projected["checkpoint"] == result.result["checkpoint"]
    assert "evidence_ids" not in projected
    assert projected["relevant_evidence"] == selected_evidence(*(item.id for item in sources[:7]))


@pytest.mark.parametrize("character", ["x", "\u00e9", "\x01", '"'])
def test_full_checkpoints_survive_repository_and_prompt_roundtrip(
    character, conversation_repository_factory, conversation_tool_exchange_factory,
    message_tool_repository_factory, plan_step_factory,
):
    contents = "\n" + character * 100_000 + "\nEND\n"
    call, message = conversation_tool_exchange_factory(
        tool="research", result_overrides={"created_at": "2026-11-28T00:00:00Z"},
    )
    repository, cursor = conversation_repository_factory()
    cursor.fetchone.side_effect = [asdict(call), asdict(message)]
    tools = message_tool_repository_factory(repository=repository)
    step = plan_step_factory(tool="research")
    result = ToolResult(tool_name="research", result=AgentToolResult(
        checkpoints=contents, relevant_evidence=selected_evidence(), scratchpad="",
    ).model_dump(mode="json"))

    result_id = tools.append_tool_call(message.roundtrip_id, None, step, output_payload=result)

    inserts = [args.args for args in cursor.execute.call_args_list if "INSERT INTO conversation_message" in args.args[0]]
    # Inspect the actual JSONB adapter payload after both repository layers.
    stored_payload = json.loads(json.dumps(inserts[-1][1][6].obj))
    assert stored_payload["output_payload"]["result"]["checkpoints"] == contents
    cursor.fetchall.return_value = [{**asdict(message), "payload": stored_payload}]

    restored = tools.list_tool_messages(
        type=tools.ListType.RESULTS,
        message_ids=[result_id],
    )[0]
    model_payload = _model_facing_tool_result(restored)

    assert restored.result["checkpoints"] == contents
    assert model_payload["result"]["checkpoints"] == contents
    assert "checkpoint_path" not in model_payload["result"]
    assert "tool_call_id" not in model_payload
    assert "plan_step_id" not in model_payload


@pytest.mark.parametrize("shape", ["response", "tool_result", "message"])
def test_regular_tool_output_keeps_generic_string_limit(shape):
    value = {"contents": "x" * 5_000}
    if shape == "tool_result":
        value = ToolResult(result=value)
    elif shape == "message":
        value = {"output_payload": {"result": value}}

    projected = serialize_tool_payload(value, max_bytes=16_000)
    for field in ("output_payload", "result"):
        projected = projected.get(field, projected)

    assert len(projected["contents"]) == 4_001


def test_conversation_result_block_content_is_not_truncated():
    value = OrchestratorPayload(result=[{"content": "x" * 5_000, "evidence_ids": []}])

    projected = serialize_tool_payload(value, max_bytes=16_000)

    assert projected["result"][0]["content"] == "x" * 5_000
