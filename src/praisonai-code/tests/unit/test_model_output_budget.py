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


@pytest.mark.parametrize(
    ("spec", "budget", "explicit", "expected"),
    [
        (None, 16000, True, {"model": "gpt-6-luna", "max_tokens": 16000}),
        (None, 12000, True, {"model": "gpt-6-luna", "max_tokens": 12000}),
        (None, 16000, False, None),
        ({}, 16000, True, {"model": "gpt-6-luna", "max_tokens": 16000}),
        ({}, 16000, False, {}),
    ],
)
def test_llm_spec_budget_explicit_default_is_preserved(
    monkeypatch, spec, budget, explicit, expected
):
    monkeypatch.setattr("praisonaiagents.Agent._get_default_model", lambda: "gpt-6-luna")
    assert (
        run_command._llm_spec_with_max_tokens(spec, None, budget, explicit=explicit)
        == expected
    )


def test_wire_run_agent_config_preserves_explicit_default_max_tokens(monkeypatch):
    monkeypatch.setattr("praisonaiagents.Agent._get_default_model", lambda: "gpt-6-luna")

    base_kwargs = dict(
        model=None,
        max_tokens=16000,
        tools=None,
        toolset=None,
        mcp=None,
        mcp_env=None,
        mcp_servers=None,
        memory=False,
        approval=None,
        approve_all_tools=False,
        approval_timeout=None,
        permissions_config=None,
        session_id=None,
        auto_save_name=None,
        no_rules=True,
        instructions=None,
        verbose=False,
    )

    explicit_cfg = {}
    run_command._wire_run_agent_config(
        explicit_cfg, max_tokens_explicit=True, **base_kwargs
    )
    assert explicit_cfg["llm"] == {"model": "gpt-6-luna", "max_tokens": 16000}

    implicit_cfg = {}
    run_command._wire_run_agent_config(
        implicit_cfg, max_tokens_explicit=False, **base_kwargs
    )
    assert implicit_cfg["llm"] is None


def _install_stub_agent(monkeypatch, captured):
    class _StubAgent:
        @staticmethod
        def _get_default_model():
            return "gpt-6-luna"

        def __init__(self, **kwargs):
            captured.append(kwargs)
            self.last_stop_reason = None

        def start(self, prompt):
            return "ok"

    monkeypatch.setattr("praisonaiagents.Agent", _StubAgent)
    monkeypatch.setattr(run_command, "_start_agent", lambda agent, prompt: "ok")
    return _StubAgent


def test_run_prompt_in_process_preserves_explicit_default_max_tokens(monkeypatch):
    captured = []
    _install_stub_agent(monkeypatch, captured)
    monkeypatch.setattr(run_command, "_try_attach_runtime", lambda *a, **k: False)
    monkeypatch.setattr(run_command, "_maybe_autostart_runtime", lambda *a, **k: None)
    monkeypatch.setattr(run_command, "_record_session_usage", lambda *a, **k: None)
    monkeypatch.setattr(run_command, "_begin_manifest_run", lambda *a, **k: None)
    monkeypatch.setattr(run_command, "_end_manifest_run", lambda *a, **k: None)

    run_command._run_prompt(
        "hello",
        model=None,
        max_tokens=16000,
        max_tokens_explicit=True,
        output_mode="actions",
        no_save=True,
        no_rules=True,
    )
    run_command._run_prompt(
        "hello",
        model=None,
        max_tokens=16000,
        max_tokens_explicit=False,
        output_mode="actions",
        no_save=True,
        no_rules=True,
    )
    run_command._run_prompt(
        "hello",
        model=None,
        max_tokens=16000,
        max_tokens_explicit=None,
        output_mode="actions",
        no_save=True,
        no_rules=True,
    )

    assert len(captured) == 3
    assert captured[0]["llm"] == {"model": "gpt-6-luna", "max_tokens": 16000}
    assert captured[1]["llm"] is None
    assert captured[2]["llm"] is None


def test_run_custom_agent_preserves_explicit_default_max_tokens(monkeypatch):
    captured = []
    _install_stub_agent(monkeypatch, captured)
    monkeypatch.setattr(run_command, "_auto_discover_project_tools", lambda *a, **k: [])
    monkeypatch.setattr(run_command, "_record_session_usage", lambda *a, **k: None)

    run_command._run_custom_agent(
        {"name": "helper"},
        "hello",
        model=None,
        max_tokens=16000,
        max_tokens_explicit=True,
        no_save=True,
        no_rules=True,
    )
    run_command._run_custom_agent(
        {"name": "helper"},
        "hello",
        model=None,
        max_tokens=16000,
        max_tokens_explicit=False,
        no_save=True,
        no_rules=True,
    )

    assert len(captured) == 2
    assert captured[0]["llm"] == {"model": "gpt-6-luna", "max_tokens": 16000}
    assert captured[1]["llm"] is None


def test_run_prompt_profiled_preserves_explicit_default_max_tokens(monkeypatch):
    captured = []
    _install_stub_agent(monkeypatch, captured)
    monkeypatch.setattr(run_command, "_record_session_usage", lambda *a, **k: None)

    run_command._run_prompt_profiled(
        "hello",
        model=None,
        max_tokens=16000,
        max_tokens_explicit=True,
        no_save=True,
        no_rules=True,
    )
    run_command._run_prompt_profiled(
        "hello",
        model=None,
        max_tokens=16000,
        max_tokens_explicit=False,
        no_save=True,
        no_rules=True,
    )

    assert len(captured) == 2
    assert captured[0]["llm"] == {"model": "gpt-6-luna", "max_tokens": 16000}
    assert captured[1]["llm"] is None


@pytest.mark.parametrize(
    ("extra_args", "hook_name"),
    [
        (["--agent", "helper"], "_run_custom_agent"),
        (["--profile"], "_run_prompt_profiled"),
        ([], "_run_prompt"),
    ],
)
def test_run_cli_threads_max_tokens_explicit(monkeypatch, extra_args, hook_name):
    from typer.testing import CliRunner

    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda **kwargs: kwargs.get("model"),
    )
    monkeypatch.setattr(
        "praisonai_code.cli.configuration.model_resolver.explain_default_model",
        lambda use_recent=False: ("gpt-6-luna", "default"),
    )
    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: None,
    )
    monkeypatch.setattr(
        "praisonai_code.cli.features.custom_definitions.load_agent_from_name",
        lambda name: {"name": name},
    )

    calls = []

    def _capture(*args, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(run_command, hook_name, _capture)

    runner = CliRunner()
    res_explicit = runner.invoke(
        run_command.app, [*extra_args, "--max-tokens", "16000", "hello"]
    )
    assert res_explicit.exit_code == 0, res_explicit.output

    res_omitted = runner.invoke(run_command.app, [*extra_args, "hello"])
    assert res_omitted.exit_code == 0, res_omitted.output

    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 16000
    assert calls[0]["max_tokens_explicit"] is True
    assert calls[1]["max_tokens"] == 16000
    assert calls[1]["max_tokens_explicit"] is False
