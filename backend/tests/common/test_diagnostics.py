from common.logging.diagnostics import build_llm_call_payload


def test_build_llm_call_payload_promotes_compact_input_and_output_metadata() -> None:
    payload = build_llm_call_payload(
        {
            "model": "test-model",
            "metadata": {
                "input": {"hash": "input-hash", "message_count": 2},
                "output": {"hash": "output-hash", "preview": "ok"},
            },
        }
    )

    assert payload["input_object"] == {"hash": "input-hash", "message_count": 2}
    assert payload["output_object"] == {"hash": "output-hash", "preview": "ok"}
    assert payload["metadata"] == {}
