"""Legacy ``--output json`` status mirrors modern run -o json."""

from types import SimpleNamespace

from praisonai.cli.legacy.direct_prompt import (
    _legacy_json_error_text,
    _legacy_json_terminal_status,
)


def test_autonomy_max_iterations_is_truncated_not_ok():
    agent = SimpleNamespace(last_stop_reason=None)
    result = SimpleNamespace(
        success=False,
        output="Max iterations reached",
        completion_reason="max_iterations",
    )
    assert _legacy_json_terminal_status(agent, result.output, result) == "truncated"


def test_provider_refusal_with_empty_output():
    agent = SimpleNamespace(last_stop_reason="refused")
    assert _legacy_json_terminal_status(agent, "", None) == "refused"


def test_nonempty_output_without_stop_is_ok():
    agent = SimpleNamespace(last_stop_reason=None)
    assert _legacy_json_terminal_status(agent, "hello", SimpleNamespace(success=True)) == "ok"


def test_json_error_redacts_credentials():
    text = _legacy_json_error_text(Exception("Bearer sk-live-abcdef1234567890"))
    assert "sk-live" not in text