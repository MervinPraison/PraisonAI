"""Unit tests for empty names=[] and allowed_tools=[] handling in MCP loader and MCP."""

import importlib
import json
from types import SimpleNamespace

import pytest

from praisonaiagents.mcp.loader import build_mcp, load_mcp_tools
from praisonaiagents.mcp.mcp import MCP
from praisonaiagents.mcp.mcp_utils import filter_tools_by_allowlist
from praisonaiagents.memory.mcp_config import MCPConfig


class _RecordingMCP:
    """Minimal MCP stand-in that records filter calls."""

    def __init__(self):
        self.filter_calls = []

    def apply_tool_filters(self, *, allowed_tools=None, disabled_tools=None):
        self.filter_calls.append((allowed_tools, disabled_tools))
        return self

    def with_tool_prefix(self, prefix):
        return self


def _make_tool(name: str):
    def _fn():
        return name

    _fn.__name__ = name
    return _fn


def test_load_mcp_tools_empty_names_with_configs_starts_nothing():
    """Explicit names=[] returns [] without instantiating any server."""
    instantiated = []
    cfg = SimpleNamespace(
        name="server_a",
        enabled=True,
        to_mcp_instance=lambda: instantiated.append("server_a") or _RecordingMCP(),
    )

    assert load_mcp_tools(names=[], configs=[cfg]) == []
    assert instantiated == []


def test_load_mcp_tools_empty_names_from_disk_starts_nothing(tmp_path, monkeypatch):
    """Explicit names=[] does not fall back to loading all enabled configs from disk."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    mcp_dir = tmp_path / "mcp"
    mcp_dir.mkdir()
    (mcp_dir / "filesystem.json").write_text(
        json.dumps({"name": "filesystem", "command": "echo", "args": ["ok"], "enabled": True})
    )

    instantiated = []
    fake = _RecordingMCP()
    monkeypatch.setattr(
        MCPConfig,
        "to_mcp_instance",
        lambda self: instantiated.append(self.name) or fake,
    )

    assert load_mcp_tools(names=[]) == []
    assert instantiated == []
    assert load_mcp_tools(names=None) == [fake]
    assert instantiated == ["filesystem"]


def test_load_mcp_tools_empty_allowed_tools_calls_apply_tool_filters():
    """Explicit allowed_tools=[] still invokes apply_tool_filters(allowed_tools=[])."""
    dummy_mcp = _RecordingMCP()
    dummy_cfg = SimpleNamespace(
        name="server_b",
        enabled=True,
        allowed_tools=[],
        to_mcp_instance=lambda: dummy_mcp,
    )

    loaded = load_mcp_tools(names=["server_b"], configs=[dummy_cfg])
    assert loaded == [dummy_mcp]
    assert dummy_mcp.filter_calls == [([], None)]


def test_load_mcp_tools_empty_allowed_tools_does_not_fallback_to_include_tools():
    """Explicit allowed_tools=[] takes precedence over include_tools."""
    dummy_mcp = _RecordingMCP()
    dummy_cfg = SimpleNamespace(
        name="server_c",
        enabled=True,
        allowed_tools=[],
        include_tools=["read_file"],
        to_mcp_instance=lambda: dummy_mcp,
    )

    load_mcp_tools(names=["server_c"], configs=[dummy_cfg])
    assert dummy_mcp.filter_calls == [([], None)]


def test_mcp_apply_tool_filters_empty_allowlist_allows_zero_tools():
    """MCP.apply_tool_filters(allowed_tools=[]) filters out every tool, not none."""
    mcp = MCP.__new__(MCP)
    mcp.allowed_tools = None
    mcp.disabled_tools = None
    mcp.approval = None
    mcp._tools = [_make_tool("read_file"), _make_tool("write_file")]

    mcp.apply_tool_filters(allowed_tools=[])

    assert mcp.allowed_tools == []
    assert mcp._tools == []
    assert mcp._tool_permitted("read_file") is False
    assert mcp._tool_permitted("write_file") is False


def test_mcp_apply_tool_filters_empty_allowlist_overrides_disabled_tools():
    """Empty allowed_tools=[] still wins over disabled_tools and yields zero tools."""
    mcp = MCP.__new__(MCP)
    mcp.allowed_tools = None
    mcp.disabled_tools = None
    mcp.approval = None
    mcp._tools = [_make_tool("read_file"), _make_tool("write_file")]

    mcp.apply_tool_filters(allowed_tools=[], disabled_tools=["write_file"])

    assert mcp._tools == []


def test_filter_tools_by_allowlist_empty_list_returns_empty():
    """filter_tools_by_allowlist(tools, []) allows zero tools; None allows all."""
    tools = [{"name": "tool1"}, {"name": "tool2"}]
    assert filter_tools_by_allowlist(tools, []) == []
    assert filter_tools_by_allowlist(tools, None) == tools


def test_build_mcp_preserves_empty_allowed_tools():
    """build_mcp forwards explicit allowed_tools=[] to the MCP constructor."""
    captured = {}

    class _CaptureMCP:
        def __init__(self, target, **kwargs):
            captured["target"] = target
            captured["kwargs"] = kwargs

    build_mcp({"command": "echo", "allowed_tools": []}, name="srv", cls=_CaptureMCP)
    assert captured["kwargs"]["allowed_tools"] == []

@pytest.mark.parametrize("capability", ["resources", "resource_templates", "prompts"])
def test_empty_allowlist_keeps_stdio_with_synthetic_tools(monkeypatch, capability):
    module = importlib.import_module("praisonaiagents.mcp.mcp")
    runner = SimpleNamespace(
        initialized=SimpleNamespace(wait=lambda **kwargs: True),
        tools=[],
        resources=[],
        resource_templates=[],
        prompts=[],
        _init_error=None,
    )
    setattr(runner, capability, [object()])
    monkeypatch.setattr(module, "MCP_AVAILABLE", True)
    monkeypatch.setattr(module, "StdioServerParameters", lambda **kwargs: kwargs, raising=False)
    monkeypatch.setattr(module, "MCPToolRunner", lambda *args, **kwargs: runner)

    with module.MCP("fake-command", allowed_tools=[]) as client:
        assert list(client) == []
