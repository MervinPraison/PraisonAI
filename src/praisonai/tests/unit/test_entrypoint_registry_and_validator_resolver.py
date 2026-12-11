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
