"""Unit tests for MCP 2025-11-25 annotation hints on register_tool and capability tools."""

from __future__ import annotations


def test_register_tool_forwards_behavior_hints():
    from praisonai_mcp.mcp_server.registry import MCPToolRegistry

    reg = MCPToolRegistry()

    def _fn(x: str) -> str:
        """Read-only lookup."""
        return x

    reg.register(
        name="custom.read",
        handler=_fn,
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )
    schema = reg.get("custom.read").to_mcp_schema()
    ann = schema["annotations"]
    assert ann["readOnlyHint"] is True
    assert ann["destructiveHint"] is False
    assert ann["idempotentHint"] is True
    assert ann["openWorldHint"] is False

    # Default remains fail-closed (destructive=True, readOnly=False).
    reg.register(name="custom.default", handler=_fn)
    ann_default = reg.get("custom.default").to_mcp_schema()["annotations"]
    assert ann_default["readOnlyHint"] is False
    assert ann_default["destructiveHint"] is True


def test_read_only_capability_tools_expose_accurate_annotations():
    from praisonai_mcp.mcp_server.adapters.capabilities import register_capability_tools
    from praisonai_mcp.mcp_server.registry import get_tool_registry

    register_capability_tools()
    reg = get_tool_registry()

    for name in (
        "praisonai.rag.query",
        "praisonai.search",
        "praisonai.guardrails.check",
        "praisonai.rerank",
        "praisonai.moderate.check",
        "praisonai.embed.create",
        "praisonai.audio.transcribe",
        "praisonai.chat.completion",
    ):
        tool = reg.get(name)
        assert tool is not None, f"missing capability tool {name}"
        ann = tool.to_mcp_schema()["annotations"]
        assert ann["readOnlyHint"] is True, f"{name} should be readOnlyHint=True"
        assert ann["destructiveHint"] is False, f"{name} should be destructiveHint=False"
