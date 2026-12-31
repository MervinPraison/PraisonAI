"""Regression tests for YAML ``framework:`` precedence over default fallbacks.

Both ``praisonai.run()`` / ``arun()`` (``praisonai._entrypoint``) and the modern
``praisonai run <file>.yaml`` command (``praisonai_code.cli.commands.run``) must
leave ``framework`` unset unless explicitly provided by the caller so that a
YAML file's top-level ``framework:`` key is honoured by ``AgentsGenerator``.
"""
from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from praisonai.framework_adapters.base import BaseFrameworkAdapter
from praisonai.framework_adapters.registry import FrameworkAdapterRegistry


def _make_stub_adapter_cls(adapter_name: str, executed: list[str]):
    class _StubAdapter(BaseFrameworkAdapter):
        name = adapter_name

        def is_available(self) -> bool:
            return True

        def setup(self, framework_tag=None):
            return None

        def run(
            self,
            config,
            config_list,
            topic,
            *,
            tools_dict=None,
            agent_callback=None,
            task_callback=None,
            cli_config=None,
        ):
            executed.append(self.name)
            return f"ran:{self.name}"

        async def arun(
            self,
            config,
            config_list,
            topic,
            *,
            tools_dict=None,
            agent_callback=None,
            task_callback=None,
            cli_config=None,
        ):
            executed.append(self.name)
            return f"ran:{self.name}"

    _StubAdapter.__name__ = f"Stub_{adapter_name}_Adapter"
    return _StubAdapter


def _build_registry():
    executed: list[str] = []
    registry = FrameworkAdapterRegistry(discover_entry_points=False)
    registry.register("praisonai", _make_stub_adapter_cls("praisonai", executed))
    registry.register("crewai", _make_stub_adapter_cls("crewai", executed))
    return registry, executed


_ROLE_BODY = (
    "roles:\n"
    "  writer:\n"
    "    role: Writer\n"
    "    goal: Write\n"
    "    backstory: Writes text.\n"
    "    tasks:\n"
    "      draft:\n"
    "        description: Draft\n"
    "        expected_output: Text\n"
)


@pytest.mark.parametrize("use_async", [False, True], ids=["run", "arun"])
@pytest.mark.parametrize(
    "explicit_framework,yaml_framework,expected",
    [
        (None, "crewai", "crewai"),
        ("", "crewai", "crewai"),
        (None, None, "praisonai"),
        ("praisonai", "crewai", "praisonai"),
        ("crewai", "praisonai", "crewai"),
    ],
    ids=[
        "omitted-honours-yaml",
        "empty-honours-yaml",
        "both-omitted-falls-back-to-default",
        "explicit-default-overrides-yaml",
        "explicit-alt-overrides-yaml",
    ],
)
def test_entrypoint_framework_precedence(
    use_async, explicit_framework, yaml_framework, expected
):
    from praisonai import _entrypoint

    registry, executed = _build_registry()
    yaml_text = (
        f"framework: {yaml_framework}\n{_ROLE_BODY}"
        if yaml_framework is not None
        else _ROLE_BODY
    )

    with patch.object(
        _entrypoint, "_build_config_list", return_value=[{"model": "gpt-4o-mini"}]
    ), patch("praisonai.adapters.register_default_adapters"):
        call = dict(
            framework=explicit_framework,
            agent_yaml=yaml_text,
            adapter_registry=registry,
        )
        if use_async:
            result = asyncio.run(_entrypoint.arun("agents.yaml", **call))
        else:
            result = _entrypoint.run("agents.yaml", **call)

    assert result == f"ran:{expected}"
    assert executed == [expected]


@pytest.mark.parametrize("profile", [False, True], ids=["normal", "profiled"])
@pytest.mark.parametrize(
    "cli_framework,expected_arg",
    [
        (None, None),
        ("crewai", "crewai"),
        ("praisonai", "praisonai"),
    ],
)
def test_cli_run_file_only_passes_explicit_framework(
    tmp_path, monkeypatch, profile, cli_framework, expected_arg
):
    from praisonai_code.cli.commands import run as run_cmd
    from praisonai_code.cli import main as cli_main

    yaml_path = tmp_path / "agents.yaml"
    yaml_path.write_text(f"framework: crewai\n{_ROLE_BODY}")

    seen_frameworks = []

    class _FakePraisonAI:
        def __init__(self, agent_file="agents.yaml", framework="", **_kwargs):
            seen_frameworks.append(framework)
            self.agent_file = agent_file
            self.framework = framework
            self.config_list = [{"model": "gpt-4o-mini"}]
            self.args = None

        def run(self):
            return "ok"

        def main(self):
            return "ok"

    monkeypatch.setattr(cli_main, "PraisonAI", _FakePraisonAI)
    monkeypatch.setattr(run_cmd, "_record_session_usage", lambda *a, **k: None)

    if profile:
        result = run_cmd._run_from_file_profiled(
            str(yaml_path),
            framework=cli_framework,
            no_save=True,
        )
    else:
        result = run_cmd._run_from_file(
            str(yaml_path),
            framework=cli_framework,
            no_save=True,
        )

    assert result == "ok"
    assert seen_frameworks == [expected_arg]


@pytest.mark.parametrize(
    "cli_args,yaml_framework,expected",
    [
        ([], "crewai", "crewai"),
        ([], None, "praisonai"),
        (["--framework", "praisonai"], "crewai", "praisonai"),
        (["--framework", "crewai"], "praisonai", "crewai"),
    ],
    ids=[
        "cli-omitted-honours-yaml",
        "both-omitted-falls-back-to-default",
        "cli-praisonai-overrides-yaml-crewai",
        "cli-crewai-overrides-yaml-praisonai",
    ],
)
def test_cli_run_yaml_end_to_end_framework_precedence(
    tmp_path, monkeypatch, cli_args, yaml_framework, expected
):
    from typer.testing import CliRunner
    from praisonai.agents_generator import AgentsGenerator
    from praisonai.framework_adapters import registry as fw_registry
    from praisonai_code.cli.commands import run as run_cmd

    registry, executed = _build_registry()
    yaml_path = tmp_path / "agents.yaml"
    yaml_text = (
        f"framework: {yaml_framework}\n{_ROLE_BODY}"
        if yaml_framework is not None
        else _ROLE_BODY
    )
    yaml_path.write_text(yaml_text)

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fw_registry, "get_default_registry", lambda: registry)
    monkeypatch.setattr(
        "praisonai.framework_adapters.validators.get_default_registry",
        lambda: registry,
    )
    monkeypatch.setattr(
        "praisonai.agents_generator._get_default_adapter_registry",
        lambda: registry,
    )
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda model=None, interactive=True, **_kwargs: model or "gpt-4o-mini",
    )
    monkeypatch.setattr(run_cmd, "_auto_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr(run_cmd, "_record_session_usage", lambda *a, **k: None)

    orig_init = AgentsGenerator.__init__

    def _patched_init(self, *args, **kwargs):
        kwargs.setdefault("adapter_registry", registry)
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(AgentsGenerator, "__init__", _patched_init)

    result = CliRunner().invoke(
        run_cmd.app,
        [*cli_args, "--no-save", str(yaml_path)],
    )

    assert result.exit_code == 0, result.output
    assert executed == [expected]
