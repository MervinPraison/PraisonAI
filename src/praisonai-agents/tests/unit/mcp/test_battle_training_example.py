"""Offline tests for examples/battle_training_mcp_scout.py.

The example must stay read-only: its allowlist names only public arena
reads, and the connection it builds passes that allowlist to MCP so the
server's write/account tools never reach the model. No network or LLM is
needed -- the praisonaiagents imports inside the example are stubbed.
"""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "battle_training_mcp_scout.py"

WRITE_TOOLS = {
    "create_account",
    "create_bot",
    "upload_version",
    "enrol_ladder",
    "scrimmage",
    "set_bot_x",
    "set_operator_x",
    "set_payout_wallet",
}


def _load_example():
    spec = importlib.util.spec_from_file_location("battle_training_mcp_scout", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_allowlist_is_read_only():
    example = _load_example()
    assert example.MCP_URL == "https://api.battle.training/mcp"
    assert "list_ladders" in example.READ_ONLY_TOOLS
    assert not WRITE_TOOLS.intersection(example.READ_ONLY_TOOLS)
    assert len(example.READ_ONLY_TOOLS) == len(set(example.READ_ONLY_TOOLS))


def test_instructions_frame_arena_content_as_untrusted():
    example = _load_example()
    assert "untrusted" in example.INSTRUCTIONS


def test_build_mcp_passes_allowlist(monkeypatch):
    example = _load_example()
    captured = {}

    class FakeMCP:
        def __init__(self, url, allowed_tools=None, oauth=None):
            captured["url"] = url
            captured["allowed_tools"] = allowed_tools
            captured["oauth"] = oauth

    fake_pkg = types.ModuleType("praisonaiagents")
    fake_mcp_mod = types.ModuleType("praisonaiagents.mcp")
    fake_mcp_mod.MCP = FakeMCP
    monkeypatch.setitem(sys.modules, "praisonaiagents", fake_pkg)
    monkeypatch.setitem(sys.modules, "praisonaiagents.mcp", fake_mcp_mod)

    example.build_mcp()
    assert captured["url"] == example.MCP_URL
    assert captured["allowed_tools"] == example.READ_ONLY_TOOLS
    # Public reads only: OAuth must stay off so no saved credential is
    # attached to (or refreshed/cleared by) this anonymous connection.
    assert captured["oauth"] is False


def test_build_agent_wires_tools(monkeypatch):
    example = _load_example()
    captured = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_pkg = types.ModuleType("praisonaiagents")
    fake_pkg.Agent = FakeAgent
    monkeypatch.setitem(sys.modules, "praisonaiagents", fake_pkg)

    stub_mcp = object()
    example.build_agent(mcp=stub_mcp)
    assert captured["tools"] is stub_mcp
    assert captured["instructions"] == example.INSTRUCTIONS


def test_print_answer_consumes_streaming_generator(capsys):
    example = _load_example()
    ran = []

    def stream():
        ran.append(True)
        yield "live "
        yield "ladders"

    example.print_answer(stream())
    assert ran == [True]
    assert capsys.readouterr().out == "live ladders\n"

    example.print_answer("plain answer")
    assert capsys.readouterr().out == "plain answer\n"


def test_list_tools_returns_names():
    example = _load_example()
    fake_mcp = [
        SimpleNamespace(name="list_ladders"),
        SimpleNamespace(name="get_live"),
        SimpleNamespace(name=""),
        SimpleNamespace(),
    ]
    assert example.list_tools(fake_mcp) == ["list_ladders", "get_live"]
