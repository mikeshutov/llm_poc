import json
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import ToolMessage

from agent_runtime.compaction import filter_evidence, tool_result_for_prompt
from agent_runtime.execution.message_history import append_execution_messages
from agent_runtime.execution.tool_executor import run_executor
from capabilities.registry.global_registry import GLOBAL_TOOL_REGISTRY, REGISTERED_AGENTS, UnknownToolError, call_tool
from agents.delegate.profile import DELEGATE_PROFILE
from retrieval.evidence import ToolResult
from tests.fixtures.evidence import selected_evidence


@pytest.fixture
def evidence_history(checkpoint_state_factory, plan_factory, plan_step_factory, evidence_factory,
                     recording_tool_repository):
    def create(*, persisted=False):
        state = checkpoint_state_factory(profile=DELEGATE_PROFILE)
        if persisted:
            state.execution_context.roundtrip_id = uuid4()

        def seed(ids, *, tool="web_search", error=False):
            step = plan_step_factory(id=str(uuid4()), tool=tool)
            state.begin_plan(plan_factory(steps=[step]))
            evidence = [evidence_factory(id=identifier, summary=f"Body of {identifier}") for identifier in ids]
            result = ToolResult(
                tool_name=tool, plan_step_id=step.db_id, evidence=evidence,
                result={"evidence": [item.model_dump(mode="json") for item in evidence],
                        "error": "failed" if error else None, "detail": "Keep non-evidence output"},
            )
            if persisted:
                identifier = recording_tool_repository.append_tool_call(
                    state.execution_context.roundtrip_id, None, step, output_payload=result,
                )
                state.result = state.result.with_recorded_tool_call(identifier)
            else:
                state.direct_tool_results.append(result)
            append_execution_messages(state)
            return state.reasoner_message_history[-1]

        def checkpoint(ids=(), **kwargs):
            state.begin_plan(plan_factory(steps=[plan_step_factory(tool="add_checkpoint", args={
                "note": "Reviewed this interval", "relevant_evidence": selected_evidence(*ids), **kwargs,
            })]))
            run_executor(state)

        return state, seed, checkpoint

    return create


def payloads(state):
    return [json.loads(message.content) for message in state.reasoner_message_history if isinstance(message, ToolMessage)]


@pytest.mark.parametrize("persisted", [False, True])
def test_checkpoint_keeps_all_messages_and_filters_nested_evidence(evidence_history, persisted):
    state, seed, checkpoint = evidence_history(persisted=persisted)
    seed(["selected", "discarded"])
    original_call = state.reasoner_message_history[0]
    checkpoint(["selected"])

    assert len(state.reasoner_message_history) == 4
    assert state.reasoner_message_history[0] is original_call
    source, saved = payloads(state)
    assert [item["summary"] for item in source["evidence"]] == ["Body of selected"]
    assert source["result"]["evidence"] == source["evidence"]
    assert source["result"]["detail"] == "Keep non-evidence output"
    assert saved["tool_name"] == "add_checkpoint"
    assert len(state.gather_tool_results()[0].evidence) == 2
    assert [item.id for item in tool_result_for_prompt(state.gather_tool_results()[0]).evidence] == ["selected"]


def test_each_checkpoint_filters_only_its_new_interval(evidence_history):
    state, seed, checkpoint = evidence_history()
    first = seed(["first", "discarded"])
    checkpoint(["first"])
    first_content = state.reasoner_message_history[1].content
    for index in range(4):
        seed([f"new-{index}"])
    checkpoint(["new-2"])

    assert state.reasoner_message_history[1].content == first_content
    messages = payloads(state)
    assert [len(message["evidence"]) for message in messages] == [1, 0, 0, 0, 1, 0, 0]
    assert len(first.content) > len(first_content)  # Original message was not mutated.
    assert len(state.reasoner_message_history) == 14


def test_empty_selection_and_failed_checkpoints(evidence_history):
    state, seed, checkpoint = evidence_history()
    seed(["source"])
    original = state.reasoner_message_history[1].content
    checkpoint(["unknown"])
    assert state.checkpoint_history_index == 0
    assert state.reasoner_message_history[1].content == original
    assert state.checkpoints.render() == ""
    assert "Unknown evidence IDs" in payloads(state)[-1]["result"]["error"]
    checkpoint()
    assert payloads(state)[0]["evidence"] == []
    assert "Unknown evidence IDs" in payloads(state)[1]["result"]["error"]


def test_lookup_can_resurface_hidden_evidence_without_rewriting_old_interval(evidence_history):
    state, seed, checkpoint = evidence_history()
    seed(["source"])
    checkpoint()
    seed(["source"], tool="memory_lookup_evidence")
    assert payloads(state)[0]["evidence"] == []
    assert payloads(state)[2]["evidence"][0]["id"] == "source"
    checkpoint(["source"])
    assert payloads(state)[0]["evidence"] == []
    assert payloads(state)[2]["evidence"][0]["id"] == "source"


def test_same_batch_reads_remain_unreviewed(evidence_history, plan_factory, plan_step_factory, evidence_factory, monkeypatch):
    state, seed, _ = evidence_history()
    seed(["old"])

    def execute(name, **kwargs):
        if name == "add_checkpoint":
            return call_tool(name=name, **kwargs)
        return ToolResult(result={"detail": "Fresh unreviewed result"}, evidence=[evidence_factory(id="fresh")])

    monkeypatch.setattr("agent_runtime.execution.tool_executor.call_tool", execute)
    state.begin_plan(plan_factory(steps=[
        plan_step_factory(tool="web_search"),
        plan_step_factory(tool="add_checkpoint", args={"note": "Reviewed old results"}),
    ]))
    run_executor(state)
    assert payloads(state)[0]["evidence"] == []
    assert "Fresh unreviewed result" in state.reasoner_message_history[-3].content
    assert len(payloads(state)[1]["evidence"]) == 1
    assert tool_result_for_prompt(state.gather_tool_results()[1]).evidence[0].id == "fresh"
    assert len(state.reasoner_message_history) == 6


def test_persistence_targets_only_viewed_results_of_this_run(evidence_history, recording_tool_repository,
                                                            plan_step_factory):
    state, seed, checkpoint = evidence_history(persisted=True)
    first = seed(["first", "discarded"])
    unrelated = recording_tool_repository.append_tool_call(
        state.execution_context.roundtrip_id, None, plan_step_factory(tool="web_search"),
        output_payload=ToolResult(),
    )
    checkpoint(["first"])
    assert recording_tool_repository.visible_evidence == {UUID(first.id): ["first"]}
    assert unrelated not in recording_tool_repository.visible_evidence
    seed(["second"])
    checkpoint()
    assert recording_tool_repository.visible_evidence[UUID(first.id)] == ["first"]


def test_parallel_runs_have_independent_intervals(evidence_history, recording_tool_repository):
    first, seed_first, checkpoint_first = evidence_history(persisted=True)
    second, seed_second, checkpoint_second = evidence_history(persisted=True)
    second.execution_context.roundtrip_id = first.execution_context.roundtrip_id
    first_message = seed_first(["first"])
    second_message = seed_second(["second"])
    second_original = second_message.content
    checkpoint_first()
    assert recording_tool_repository.visible_evidence == {UUID(first_message.id): []}
    assert second.reasoner_message_history[1].content == second_original
    assert second.checkpoint_history_index == 0
    checkpoint_second(["second"])
    assert recording_tool_repository.visible_evidence[UUID(second_message.id)] == ["second"]
    assert payloads(first)[0]["evidence"] == []


def test_database_failure_preserves_sources_history_and_boundary(evidence_history, recording_tool_repository, monkeypatch):
    state, seed, checkpoint = evidence_history(persisted=True)
    seed(["source"])
    original = state.reasoner_message_history[1].content

    def fail(*args):
        raise RuntimeError("Database unavailable")

    monkeypatch.setattr(recording_tool_repository, "set_visible_evidence", fail)
    checkpoint()
    assert state.checkpoints.render() == ""
    assert state.checkpoint_history_index == 0
    assert state.reasoner_message_history[1].content == original
    assert "Database unavailable" in payloads(state)[-1]["result"]["error"]


def test_projection_is_occurrence_local_and_does_not_mutate_sources():
    original = {"evidence": [{"id": "keep"}, {"id": "hide"}], "result": {"evidence": [{"id": "hide"}]},
                "error": "Keep diagnostic", "text": "Do not redact hide from prose"}
    assert filter_evidence(original, None) is original
    projected = filter_evidence(original, {"keep"})
    assert projected["evidence"] == [{"id": "keep"}]
    assert projected["result"]["evidence"] == []
    assert projected["error"] == original["error"]
    assert projected["text"] == original["text"]
    assert len(original["evidence"]) == 2


def test_research_is_not_registered_by_default():
    assert "research" not in {profile.name for profile in REGISTERED_AGENTS}
    with pytest.raises(UnknownToolError):
        GLOBAL_TOOL_REGISTRY.get("research")
