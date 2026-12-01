"""AsyncTUI must honour PRAISON_TOOLS_DISABLE when it empties the tool set.

An empty result from get_interactive_tools() is a valid answer, not a load
failure, so it must not fall through to the unfiltered direct-import fallback.
"""

from praisonai_code.cli.features.interactive_tools import get_interactive_tools
from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig


def _names(tools):
    return [getattr(t, "__name__", getattr(t, "name", str(t))) for t in tools]


def test_load_tools_returns_empty_when_every_group_is_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISON_TOOLS_DISABLE", "basic,acp,lsp,mcp")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    assert get_interactive_tools(
        groups=["basic", "acp", "lsp", "mcp"], workspace=str(tmp_path)
    ) == []

    tui = AsyncTUI(config=AsyncTUIConfig(workspace=str(tmp_path), no_rules=True))
    assert tui._load_tools() == []
    agent = tui._get_agent()
    assert agent.autonomy_enabled
    assert agent.tools == []


def test_load_tools_still_loads_basic_tools_when_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISON_TOOLS_DISABLE", "acp,lsp,mcp")

    tui = AsyncTUI(config=AsyncTUIConfig(workspace=str(tmp_path)))
    names = _names(tui._load_tools())

    assert "read_file" in names
    assert "execute_command" in names
