"""LLMGuardrail.__call__ must ask an LLM instance for its verdict quietly.

``Agent(model="provider/model", guardrails="...")`` hands the agent's ``LLM``
to the guardrail. ``LLM.get_response`` defaults to ``verbose=True`` and
``stream=True``, so without explicit options every check printed the
validation prompt and its PASS/FAIL reply to the user's console.
"""

from praisonaiagents.guardrails.llm_guardrail import LLMGuardrail


class _RecordingLLM:
    """Stub with the SDK LLM's get_response interface and its defaults."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def get_response(self, prompt, verbose=True, markdown=True, stream=True, **kwargs):
        self.calls.append({"verbose": verbose, "markdown": markdown, "stream": stream, **kwargs})
        return self.reply


def test_call_asks_get_response_without_display():
    llm = _RecordingLLM("PASS")
    guardrail = LLMGuardrail(description="must be polite", llm=llm)

    is_valid, _ = guardrail("Hello there")

    assert is_valid is True
    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call["verbose"] is False
    assert call["markdown"] is False
    assert call["stream"] is False
    assert call["temperature"] == 0.1


def test_call_and_llm_validate_use_same_display_options():
    llm = _RecordingLLM("FAIL: rude")
    guardrail = LLMGuardrail(description="must be polite", llm=llm)

    call_valid, _ = guardrail("output")
    validate_valid, _ = guardrail._llm_validate("output", "must be polite")

    assert call_valid is validate_valid is False
    via_call, via_validate = llm.calls
    for key in ("verbose", "markdown", "stream"):
        assert via_call[key] == via_validate[key]
