"""Tests for model-aware ``run --max-tokens`` resolution."""

from types import SimpleNamespace

import pytest

from praisonai_code.cli.commands import run as run_command


@pytest.mark.parametrize("ceiling", [8192, 32768])
def test_default_budget_uses_known_model_limit(monkeypatch, ceiling):
    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: ceiling,
    )

    assert run_command._resolve_max_tokens("provider/model", None) == ceiling


def test_explicit_budget_below_model_limit_is_unchanged(monkeypatch):
    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: 8192,
    )
    warnings = []
    output = SimpleNamespace(print_warning=warnings.append)

    assert run_command._resolve_max_tokens("provider/model", 2000, output=output) == 2000
    assert warnings == []


def test_explicit_budget_is_capped_with_warning(monkeypatch):
    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: 8192,
    )
    warnings = []
    output = SimpleNamespace(print_warning=warnings.append)

    assert run_command._resolve_max_tokens(
        "provider/model", 12000, output=output
    ) == 8192
    assert warnings == [
        "--max-tokens 12000 exceeds provider/model's output limit (8192); "
        "clamping to 8192"
    ]


def test_explicit_budget_warning_is_single_ndjson_event_in_stream_mode(monkeypatch):
    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: 8192,
    )
    events = []
    output = SimpleNamespace(
        mode=SimpleNamespace(value="stream-json"),
        emit_event=lambda *args, **kwargs: events.append((args, kwargs)),
        is_json_mode=True,
    )

    assert run_command._resolve_max_tokens(
        "provider/model", 12000, output=output
    ) == 8192
    assert events == [
        (
            ("warning",),
            {
                "message": "--max-tokens 12000 exceeds provider/model's output limit (8192); clamping to 8192",
                "data": {"code": "max_tokens_clamped"},
            },
        )
    ]


@pytest.mark.parametrize("model", [None, "unknown/model"])
def test_missing_model_limit_preserves_historical_default(monkeypatch, model):
    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: None,
    )

    assert run_command._resolve_max_tokens(model, None) == 16000


def test_llm_spec_budget_preserves_existing_options():
    spec = {"model": "provider/model", "temperature": 0.2}

    resolved = run_command._llm_spec_with_max_tokens(spec, None, 4096)

    assert resolved == {
        "model": "provider/model",
        "temperature": 0.2,
        "max_tokens": 4096,
    }
    assert spec == {"model": "provider/model", "temperature": 0.2}


@pytest.mark.parametrize(
    ("spec", "model", "budget", "expected"),
    [
        ("provider/model", None, 4096, {"model": "provider/model", "max_tokens": 4096}),
        ("provider/model", None, None, "provider/model"),
        (None, None, 4096, {"model": "gpt-6-luna", "max_tokens": 4096}),
        (None, None, 16000, None),  # what an omitted --max-tokens resolves to
    ],
)
def test_llm_spec_budget_for_string_or_missing_model(monkeypatch, spec, model, budget, expected):
    monkeypatch.setattr("praisonaiagents.Agent._get_default_model", lambda: "gpt-6-luna")
    assert run_command._llm_spec_with_max_tokens(spec, model, budget) == expected


def test_yaml_budget_resolution_preserves_nested_llm_value(monkeypatch):
    from praisonai.framework_adapters.praisonai_adapter import (
        _build_agent_llm_spec,
        _requested_output_budget,
        _resolve_output_budget,
    )

    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: 8192,
    )
    details = {
        "llm": {
            "model": "provider/model",
            "temperature": 0.2,
            "max_tokens": 2048,
        }
    }

    # A legacy parser default must not shadow an explicit nested YAML value.
    assert _requested_output_budget(details, {"max_tokens": 16000}) == 2048
    assert _resolve_output_budget("provider/model", 2048) == 2048
    spec = _build_agent_llm_spec(details["llm"], "provider/model", 2048)
    assert spec == {
        "model": "provider/model",
        "temperature": 0.2,
        "max_tokens": 2048,
    }


def test_yaml_explicit_cli_budget_wins_over_nested_value():
    from praisonai.framework_adapters.praisonai_adapter import (
        _requested_output_budget,
    )

    details = {"llm": {"model": "provider/model", "max_tokens": 2048}}
    assert _requested_output_budget(
        details,
        {"max_tokens": 4096, "_max_tokens_explicit": True},
    ) == 4096


def test_agents_generator_does_not_apply_unmarked_legacy_default():
    from praisonai.agents_generator import AgentsGenerator

    generator = AgentsGenerator.__new__(AgentsGenerator)
    generator.logger = SimpleNamespace(debug=lambda *args, **kwargs: None)
    config = {"roles": {"writer": {"llm": {"model": "provider/model", "max_tokens": 2048}}}}

    generator._merge_cli_config(config, {"max_tokens": 16000})

    assert "max_tokens" not in config["roles"]["writer"]
    assert config["roles"]["writer"]["llm"]["max_tokens"] == 2048
