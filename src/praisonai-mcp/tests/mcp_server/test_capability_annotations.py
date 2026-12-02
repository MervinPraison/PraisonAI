from praisonai_mcp.mcp_server import registry
from praisonai_mcp.mcp_server.adapters.capabilities import register_capability_tools


def test_registration_honors_boolean_annotations_and_preserves_other_metadata():
    tools = registry.MCPToolRegistry()
    hints = {
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": False,
        "custom": "metadata",
    }
    tools.register("custom.lookup", lambda: None, annotations=hints)
    tools.register("custom.default", lambda: None)
    tools.register("custom.invalid", lambda: None, annotations={
        "readOnlyHint": "false",
        "destructiveHint": 0,
        "idempotentHint": 1,
        "openWorldHint": None,
    })

    assert tools.get("custom.lookup").to_mcp_schema()["annotations"] == hints
    defaults = {
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": False,
        "openWorldHint": True,
    }
    for name in ("custom.default", "custom.invalid"):
        assert tools.get(name).to_mcp_schema()["annotations"] == defaults
    matches, _, _ = tools.search(read_only=True)
    assert [tool["name"] for tool in matches] == ["custom.lookup"]


def test_capability_registration_marks_provider_backed_reads(monkeypatch):
    tools = registry.MCPToolRegistry()
    monkeypatch.setattr(registry, "_tool_registry", tools)
    register_capability_tools()

    reads = {
        "praisonai.audio.transcribe",
        "praisonai.embed.create",
        "praisonai.moderate.check",
        "praisonai.chat.completion",
        "praisonai.rerank",
        "praisonai.rag.query",
        "praisonai.search",
        "praisonai.guardrails.check",
    }
    matches, _, _ = tools.search(read_only=True)
    assert {tool["name"] for tool in matches} == reads
    for tool in matches:
        annotations = tool["annotations"]
        assert annotations["readOnlyHint"] is True
        assert annotations["destructiveHint"] is False
        assert annotations["openWorldHint"] is True

    image_hints = tools.get("praisonai.images.generate").to_mcp_schema()["annotations"]
    assert image_hints["readOnlyHint"] is False
    assert image_hints["destructiveHint"] is True
