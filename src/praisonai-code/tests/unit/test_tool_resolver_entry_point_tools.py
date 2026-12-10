"""Regression tests: a tool published under the documented ``praisonai.tools``
entry-point group must be loadable by bare name through ``ToolResolver`` (the
path used by ``praisonai run --tools``, YAML ``tools:`` and CLI agent loading),
not only listed by discovery (#7360).

The resolver reaches that group through its ``core-registry`` source, which
delegates to ``praisonaiagents.tools.registry.get_tool`` and its lazy
``discover_plugins`` scan. These tests pin that wiring end to end.
"""

from unittest.mock import MagicMock, patch

import pytest

import praisonaiagents.tools.registry as core_registry
from praisonaiagents.tools.base import BaseTool

from praisonai_code.tool_resolver import ToolResolver, ToolSourceRegistry


def _ep(name, obj):
    ep = MagicMock()
    ep.name = name
    ep.load.return_value = obj
    return ep


@pytest.fixture
def isolated_core_registry(monkeypatch, tmp_path):
    """Fresh global core registry + fake entry points; restored afterwards."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(core_registry, "_global_registry", core_registry.ToolRegistry())
    groups = {}

    def fake_entry_points(*, group):
        return list(groups.get(group, []))

    with patch.object(core_registry, "_get_entry_points", return_value=fake_entry_points):
        yield groups


def _resolver(tmp_path):
    # No local tools.py, no third-party ToolSource plugins: only the default chain.
    return ToolResolver(
        tools_py_path=str(tmp_path / "tools.py"),
        source_registry=ToolSourceRegistry(discover_entry_points=False),
    )


def test_function_tool_from_praisonai_tools_group_resolves_by_name(
    isolated_core_registry, tmp_path
):
    def zz_ep_hello_7360(who: str) -> str:
        """Say hello."""
        return f"hello {who}"

    isolated_core_registry["praisonai.tools"] = [_ep("zz_ep_hello_7360", zz_ep_hello_7360)]

    tool = _resolver(tmp_path).resolve("zz_ep_hello_7360")

    assert tool is zz_ep_hello_7360
    assert tool("you") == "hello you"
    # Discovery and loadability agree on the same name.
    assert "zz_ep_hello_7360" in core_registry.list_tools()


def test_basetool_class_from_praisonai_tools_group_is_instantiated(
    isolated_core_registry, tmp_path
):
    class ZzEpTool7360(BaseTool):
        name = "zz_ep_basetool_7360"
        description = "Echo tool"

        def run(self, text: str = "") -> str:
            return f"echo {text}"

    isolated_core_registry["praisonai.tools"] = [_ep("zz_ep_basetool_7360", ZzEpTool7360)]

    tool = _resolver(tmp_path).resolve("zz_ep_basetool_7360")

    assert isinstance(tool, ZzEpTool7360)
    assert tool.run(text="x") == "echo x"


def test_unknown_name_still_returns_none(isolated_core_registry, tmp_path):
    assert _resolver(tmp_path).resolve("zz_missing_tool_7360") is None
