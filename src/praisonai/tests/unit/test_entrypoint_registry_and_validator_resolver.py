"""Regression tests: run()/arun() honour ``adapter_registry`` and
ConfigValidator shares the canonical (scope-aware) ToolResolver."""
import asyncio
from unittest.mock import MagicMock, patch

import pytest


def _fake_registry():
    registry = MagicMock()
    registry.pick_default.return_value = "fake"
    adapter = MagicMock()
    adapter.name = "fake"
    registry.create.return_value = adapter
    return registry, adapter


def test_resolve_run_inputs_uses_supplied_registry():
    from praisonai import _entrypoint

    registry, adapter = _fake_registry()
    with patch.object(_entrypoint, "_build_config_list", return_value=[{}]), \
            patch("praisonai.framework_adapters.registry.get_default_registry") as default:
        got_adapter, config_list = _entrypoint._resolve_run_inputs(None, registry)

    default.assert_not_called()
    registry.pick_default.assert_called_once_with()
    registry.create.assert_called_once_with("fake")
    assert got_adapter is adapter
    assert config_list == [{}]


@pytest.mark.parametrize("use_async", [False, True])
def test_run_and_arun_forward_adapter_registry(use_async):
    from praisonai import _entrypoint

    registry, adapter = _fake_registry()
    gen = MagicMock()
    gen.__enter__.return_value = gen
    gen.generate_crew_and_kickoff.return_value = "ok"

    async def _akick():
        return "ok"

    gen.agenerate_crew_and_kickoff.side_effect = _akick

    with patch.object(_entrypoint, "_build_config_list", return_value=[{}]), \
            patch("praisonai.adapters.register_default_adapters"), \
            patch("praisonai.agents_generator.AgentsGenerator", return_value=gen) as cls:
        if use_async:
            result = asyncio.run(
                _entrypoint.arun("agents.yaml", adapter_registry=registry)
            )
        else:
            result = _entrypoint.run("agents.yaml", adapter_registry=registry)

    assert result == "ok"
    registry.create.assert_called_once_with("fake")
    kwargs = cls.call_args.kwargs
    assert kwargs["adapter_registry"] is registry
    assert kwargs["adapter"] is adapter
    assert "adapter_registry" not in (kwargs.get("cli_config") or {})


@pytest.mark.parametrize("use_async", [False, True])
def test_run_and_arun_forward_callbacks(use_async):
    from praisonai import _entrypoint

    registry, _adapter = _fake_registry()
    gen = MagicMock()
    gen.__enter__.return_value = gen
    gen.generate_crew_and_kickoff.return_value = "ok"

    async def _akick():
        return "ok"

    gen.agenerate_crew_and_kickoff.side_effect = _akick

    def on_step(*_a, **_k):
        pass

    def on_task(*_a, **_k):
        pass

    with patch.object(_entrypoint, "_build_config_list", return_value=[{}]), \
            patch("praisonai.adapters.register_default_adapters"), \
            patch("praisonai.agents_generator.AgentsGenerator", return_value=gen) as cls:
        call = dict(adapter_registry=registry,
                    agent_callback=on_step, task_callback=on_task)
        if use_async:
            result = asyncio.run(_entrypoint.arun("agents.yaml", **call))
        else:
            result = _entrypoint.run("agents.yaml", **call)

    assert result == "ok"
    kwargs = cls.call_args.kwargs
    assert kwargs["agent_callback"] is on_step
    assert kwargs["task_callback"] is on_task
    cli_config = kwargs.get("cli_config") or {}
    assert "agent_callback" not in cli_config
    assert "task_callback" not in cli_config


def test_config_validator_defaults_to_shared_resolver(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from praisonai.config.validator import ConfigValidator
    from praisonai.tool_resolver import (
        ToolResolver,
        _get_default_resolver,
        scoped_resolver,
    )

    assert ConfigValidator().tool_resolver is _get_default_resolver()

    scoped = ToolResolver()
    with scoped_resolver(scoped):
        assert ConfigValidator().tool_resolver is scoped

    explicit = ToolResolver()
    assert ConfigValidator(tool_resolver=explicit).tool_resolver is explicit


@pytest.mark.parametrize("has_file,allowed,hinted", [
    (True, None, True), (True, "true", False), (False, None, False)])
def test_unknown_tool_error_names_the_switch_for_a_skipped_tools_py(tmp_path, monkeypatch, has_file, allowed, hinted):
    from praisonai.config.validator import ConfigValidator
    from praisonai.tool_resolver import ToolResolver

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", allowed or "false")
    if has_file:
        (tmp_path / "tools.py").write_text("def other(): pass\n")
    result = ConfigValidator(ToolResolver()).validate_yaml_string(
        "roles:\n  a: {role: r, goal: g, backstory: b, tools: [zz_local_only]}\n")
    error, = [e for e in result.errors if "Unknown tool 'zz_local_only'" in e]
    assert ("PRAISONAI_ALLOW_LOCAL_TOOLS=true in the environment" in error) is hinted


_ONE_UNKNOWN_TOOL = "roles:\n  a: {role: r, goal: g, backstory: b, tools: [zz_local_only]}\n"


def test_unknown_tool_error_for_a_tools_py_outside_the_working_directory(tmp_path, monkeypatch):
    """Local tools load from the working directory only, so the switch alone would not help."""
    from praisonai.config.validator import ConfigValidator
    from praisonai.tool_resolver import ToolResolver

    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path / "work")
    monkeypatch.delenv("PRAISONAI_ALLOW_LOCAL_TOOLS", raising=False)
    tools_py = tmp_path / "tools.py"
    tools_py.write_text("def other(): pass\n")
    result = ConfigValidator(ToolResolver(str(tools_py))).validate_yaml_string(_ONE_UNKNOWN_TOOL)
    error, = [e for e in result.errors if "Unknown tool 'zz_local_only'" in e]
    assert f"{tools_py.resolve()} was not loaded: it is outside the working directory" in error
    assert "PRAISONAI_ALLOW_LOCAL_TOOLS" not in error


def test_validation_continues_when_tools_py_cannot_be_checked(tmp_path, monkeypatch):
    from pathlib import Path

    from praisonai.config.validator import ConfigValidator
    from praisonai.tool_resolver import ToolResolver

    is_file = Path.is_file

    def denied(self, *args, **kwargs):
        if self.name == "tools.py":
            raise PermissionError(13, "Permission denied", str(self))
        return is_file(self, *args, **kwargs)

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRAISONAI_ALLOW_LOCAL_TOOLS", raising=False)
    monkeypatch.setattr(Path, "is_file", denied)
    validator = ConfigValidator(ToolResolver())
    assert validator.validate_yaml_string("roles:\n  a: {role: r, goal: g, backstory: b}\n").valid
    error, = validator.validate_yaml_string(_ONE_UNKNOWN_TOOL).errors
    assert "Unknown tool 'zz_local_only'" in error and "was not loaded" not in error


def test_yaml_runner_accepts_tool_alias(tmp_path, monkeypatch):
    import yaml

    from praisonai.agents_generator import AgentsGenerator
    from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter
    from praisonai.tool_registry import ToolRegistry
    from praisonai.tool_resolver import ToolResolver, ToolSourceRegistry

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_ALLOW_LOCAL_TOOLS", raising=False)

    def order_lookup():
        return "looked up"

    requested = "order-lookup"
    registry = ToolRegistry()
    registry.register_function("order_lookup", order_lookup)
    resolver = ToolResolver(registry=registry, source_registry=ToolSourceRegistry())
    config = {
        "roles": {
            "support": {
                "role": "Support",
                "goal": "Look up orders",
                "backstory": "Helps customers",
                "tools": [requested],
            }
        }
    }

    def run_adapter(self, config, config_list, topic, *, tools_dict, **kwargs):
        assert tools_dict[requested] is order_lookup
        return tools_dict[requested]()

    monkeypatch.setattr(PraisonAIAdapter, "run", run_adapter)

    with AgentsGenerator(
        agent_file=None,
        framework="praisonai",
        config_list=[],
        agent_yaml=yaml.safe_dump(config),
        tool_resolver=resolver,
    ) as generator:
        assert generator.generate_crew_and_kickoff() == "looked up"
