"""Deterministic unit tests for computer MCP tool registration and dispatch."""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import types

import pytest

from praisonai_mcp.computer_tools import (
    COMPUTER_TOOL_NAMES,
    MAX_ANNOTATE_SHAPES,
    register_computer_mcp_tools,
)
from praisonai_mcp.mcp_server.registry import MCPToolRegistry
from praisonai_mcp.mcp_server.server import MCPServer

# Minimal valid 1x1 PNG bytes (magic header + IHDR/IDAT/IEND).
_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)
_TINY_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


def test_register_computer_mcp_tools_registers_expected_schemas_and_hints():
    registry = MCPToolRegistry()
    server = MCPServer(name="test-computer", tool_registry=registry)

    names = register_computer_mcp_tools(server, mode="guide")
    assert tuple(names) == COMPUTER_TOOL_NAMES
    assert len(names) == 7

    schemas = {schema["name"]: schema for schema in registry.list_schemas()}
    assert set(schemas) == {
        "computer_observe",
        "computer_guide",
        "computer_act",
        "computer_annotate",
        "computer_stop",
        "computer_decide",
        "computer_set_mode",
    }

    assert schemas["computer_act"]["annotations"]["destructiveHint"] is True
    assert schemas["computer_observe"]["annotations"]["readOnlyHint"] is True
    assert schemas["computer_observe"]["annotations"]["destructiveHint"] is False
    assert schemas["computer_decide"]["annotations"]["readOnlyHint"] is True
    assert schemas["computer_decide"]["annotations"]["destructiveHint"] is False
    assert schemas["computer_guide"]["annotations"]["destructiveHint"] is False
    assert schemas["computer_annotate"]["annotations"]["destructiveHint"] is False
    assert schemas["computer_stop"]["annotations"]["destructiveHint"] is False
    assert schemas["computer_set_mode"]["annotations"]["destructiveHint"] is False

    # Batch shapes schema on computer_annotate capped at 16.
    shapes_prop = schemas["computer_annotate"]["inputSchema"]["properties"]["shapes"]
    assert shapes_prop["type"] == "array"
    assert shapes_prop["maxItems"] == MAX_ANNOTATE_SHAPES == 16


def test_computer_tools_return_clean_error_when_package_missing(monkeypatch):
    real_import = importlib.import_module

    def _blocked_import(name, *args, **kwargs):
        if name == "praisonai.computer" or name.startswith("praisonai.computer."):
            raise ModuleNotFoundError("No module named 'praisonai.computer'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _blocked_import)

    registry = MCPToolRegistry()
    server = MCPServer(name="test-computer-missing", tool_registry=registry)
    register_computer_mcp_tools(server, mode="guide")

    async def _call():
        return await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "computer_observe", "arguments": {}},
            }
        )

    resp = asyncio.run(_call())
    assert resp is not None
    result = resp["result"]
    assert result["isError"] is True
    text = result["content"][0]["text"]
    assert "pip install praisonai" in text


def test_computer_tools_dispatch_to_lazy_computer_tools_backend(monkeypatch):
    recorded = {}

    class _FakeComputerTools:
        def __init__(self, mode="guide", driver=None):
            recorded["init"] = {"mode": mode, "driver": driver}
            self.mode = mode

        def observe(self, display_id=None, include_a11y=True, include_image=True):
            return {"display_id": display_id or "main", "include_a11y": include_a11y}

        def guide(self, instruction, x=None, y=None, label=None):
            return {"guided": instruction, "x": x, "y": y, "label": label}

        def act(self, verb, x=None, y=None, text=None):
            return {"acted": verb, "x": x, "y": y, "text": text}

        def annotate(self, kind, x=None, y=None, label=None):
            return {"kind": kind, "x": x, "y": y, "label": label}

        def stop(self, reason=None):
            return {"stopped": True, "reason": reason}

        def decide(self, instruction, target_ref=None, options=None):
            return {"instruction": instruction, "choice": (options or ["continue"])[0]}

        def set_mode(self, mode):
            prev = self.mode
            self.mode = mode
            return {"previous_mode": prev, "mode": mode}

    fake_mod = types.ModuleType("praisonai.computer")
    fake_mod.ComputerTools = _FakeComputerTools

    real_import = importlib.import_module

    def _fake_import(name, *args, **kwargs):
        if name == "praisonai.computer":
            return fake_mod
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    fake_driver = object()
    registry = MCPToolRegistry()
    server = MCPServer(name="test-computer-ok", tool_registry=registry)
    register_computer_mcp_tools(server, mode="act", driver=fake_driver)

    async def _run():
        obs = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "computer_observe", "arguments": {"display_id": "d1"}},
            }
        )
        act = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "computer_act", "arguments": {"verb": "click", "x": 500, "y": 400}},
            }
        )
        ann = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "computer_annotate", "arguments": {"kind": "box", "label": "Submit"}},
            }
        )
        dec = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "computer_decide",
                    "arguments": {"instruction": "Should we click?", "options": ["yes", "no"]},
                },
            }
        )
        mode_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "computer_set_mode", "arguments": {"mode": "guide"}},
            }
        )
        stop_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "computer_stop", "arguments": {"reason": "user_esc"}},
            }
        )
        return obs, act, ann, dec, mode_resp, stop_resp

    obs, act, ann, dec, mode_resp, stop_resp = asyncio.run(_run())
    assert recorded["init"] == {"mode": "act", "driver": fake_driver}
    assert obs["result"]["isError"] is False
    assert json.loads(obs["result"]["content"][0]["text"]) == {
        "display_id": "d1",
        "include_a11y": True,
    }
    assert act["result"]["isError"] is False
    assert json.loads(act["result"]["content"][0]["text"]) == {
        "acted": "click",
        "x": 500,
        "y": 400,
        "text": None,
    }
    assert ann["result"]["isError"] is False
    assert json.loads(ann["result"]["content"][0]["text"]) == {
        "kind": "box",
        "x": None,
        "y": None,
        "label": "Submit",
    }
    assert dec["result"]["isError"] is False
    assert json.loads(dec["result"]["content"][0]["text"]) == {
        "instruction": "Should we click?",
        "choice": "yes",
    }
    assert mode_resp["result"]["isError"] is False
    assert json.loads(mode_resp["result"]["content"][0]["text"]) == {
        "previous_mode": "act",
        "mode": "guide",
    }
    assert stop_resp["result"]["isError"] is False
    assert json.loads(stop_resp["result"]["content"][0]["text"]) == {
        "stopped": True,
        "reason": "user_esc",
    }


def test_computer_observe_returns_mcp_image_content_without_structured_content(monkeypatch):
    """computer_observe(include_image=True) forwards return_image and emits [TextContent, ImageContent]."""
    seen_kwargs = []

    class _ImageBackend:
        def __init__(self, mode="guide", driver=None):
            self.mode = mode

        def observe_screen(self, display_id=None, include_a11y=True, return_image=False):
            seen_kwargs.append(
                {
                    "display_id": display_id,
                    "include_a11y": include_a11y,
                    "return_image": return_image,
                }
            )
            meta = {"display_id": display_id or "main", "generation_id": 7, "mode": self.mode}
            if return_image:
                from praisonaiagents.tools.base import image_part, multimodal_content, text_part

                return multimodal_content(
                    text_part(json.dumps(meta)),
                    image_part(_TINY_PNG, mime="image/png", name="frame-7"),
                    output=meta,
                )
            return meta

    fake_mod = types.ModuleType("praisonai.computer")
    fake_mod.ComputerTools = _ImageBackend
    real_import = importlib.import_module

    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a, **kw: fake_mod if name == "praisonai.computer" else real_import(name, *a, **kw),
    )

    registry = MCPToolRegistry()
    server = MCPServer(name="test-computer-image", tool_registry=registry)
    register_computer_mcp_tools(server, mode="guide")

    async def _run():
        with_img = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "computer_observe", "arguments": {"include_image": True}},
            }
        )
        no_img = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "computer_observe", "arguments": {"include_image": False}},
            }
        )
        return with_img, no_img

    with_img, no_img = asyncio.run(_run())

    assert seen_kwargs[0]["return_image"] is True
    assert seen_kwargs[1]["return_image"] is False

    res_img = with_img["result"]
    assert res_img["isError"] is False
    assert "structuredContent" not in res_img
    assert len(res_img["content"]) == 2
    assert res_img["content"][0]["type"] == "text"
    assert json.loads(res_img["content"][0]["text"])["generation_id"] == 7
    assert res_img["content"][1]["type"] == "image"
    assert res_img["content"][1]["mimeType"] == "image/png"
    assert base64.b64decode(res_img["content"][1]["data"]) == _TINY_PNG

    res_no_img = no_img["result"]
    assert res_no_img["isError"] is False
    assert len(res_no_img["content"]) == 1
    assert res_no_img["content"][0]["type"] == "text"
    assert json.loads(res_no_img["content"][0]["text"])["generation_id"] == 7


def test_computer_observe_bytes_dict_emits_jpeg_image_content(monkeypatch):
    """Bytes-dict observe responses also emit proper MCP [TextContent, ImageContent]."""

    class _BytesDictBackend:
        def __init__(self, mode="guide", driver=None):
            pass

        def observe(self, include_image=True):
            return {
                "display_id": "disp-2",
                "mime_type": "image/jpeg",
                "image_bytes": _TINY_JPEG,
            }

    fake_mod = types.ModuleType("praisonai.computer")
    fake_mod.ComputerTools = _BytesDictBackend
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a, **kw: fake_mod if name == "praisonai.computer" else real_import(name, *a, **kw),
    )

    registry = MCPToolRegistry()
    server = MCPServer(name="test-computer-jpeg", tool_registry=registry)
    register_computer_mcp_tools(server, mode="guide")

    resp = asyncio.run(
        server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "computer_observe", "arguments": {"include_image": True}},
            }
        )
    )
    result = resp["result"]
    assert result["isError"] is False
    assert "structuredContent" not in result
    assert len(result["content"]) == 2
    assert result["content"][1]["type"] == "image"
    assert result["content"][1]["mimeType"] == "image/jpeg"
    assert base64.b64decode(result["content"][1]["data"]) == _TINY_JPEG
    meta = json.loads(result["content"][0]["text"])
    assert meta["display_id"] == "disp-2"
    assert "image_bytes" not in meta


def test_computer_annotate_batch_shapes_and_16_shape_cap(monkeypatch):
    """computer_annotate supports batch shapes[] and caps batches at 16 shapes."""
    calls = []

    class _AnnotateBackend:
        def __init__(self, mode="guide", driver=None):
            pass

        def annotate(self, kind="box", x=None, y=None, width=None, height=None, label="", color="#38BDF8", ttl_ms=4000):
            rec = {"kind": kind, "x": x, "y": y, "label": label, "color": color}
            calls.append(rec)
            return rec

    fake_mod = types.ModuleType("praisonai.computer")
    fake_mod.ComputerTools = _AnnotateBackend
    real_import = importlib.import_module
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, *a, **kw: fake_mod if name == "praisonai.computer" else real_import(name, *a, **kw),
    )

    registry = MCPToolRegistry()
    server = MCPServer(name="test-computer-batch", tool_registry=registry)
    register_computer_mcp_tools(server, mode="guide")

    # 20 shapes submitted -> capped at 16 with truncated=True.
    twenty_shapes = [
        {"kind": "circle" if i % 2 == 0 else "point", "x": 100 + i * 20, "y": 200, "label": f"S{i}"}
        for i in range(20)
    ]

    resp = asyncio.run(
        server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "computer_annotate",
                    "arguments": {"shapes": twenty_shapes, "color": "#22C55E"},
                },
            }
        )
    )
    result = resp["result"]
    assert result["isError"] is False
    data = json.loads(result["content"][0]["text"])
    assert data["count"] == 16
    assert data["truncated"] is True
    assert len(data["annotations"]) == 16
    assert len(calls) == 16
    assert data["annotations"][0]["kind"] == "circle"
    assert data["annotations"][1]["kind"] == "point"
    assert data["annotations"][0]["color"] == "#22C55E"


def test_computer_tools_live_integration_with_real_praisonai_computer():
    """End-to-end integration against real ComputerTools + MockComputerDriver."""
    pc = pytest.importorskip("praisonai.computer")

    driver = pc.MockComputerDriver()
    registry = MCPToolRegistry()
    server = MCPServer(name="test-computer-live", tool_registry=registry)
    register_computer_mcp_tools(server, mode="drive", driver=driver)

    async def _run():
        obs = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "computer_observe",
                    "arguments": {"include_a11y": True, "include_image": True},
                },
            }
        )
        guide = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "computer_guide",
                    "arguments": {
                        "instruction": "Click the Export button",
                        "x": 320,
                        "y": 180,
                    },
                },
            }
        )
        ann = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "computer_annotate",
                    "arguments": {
                        "kind": "box",
                        "x": 150,
                        "y": 250,
                        "label": "Submit",
                        "ttl_ms": 2500,
                    },
                },
            }
        )
        ann_batch = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 31,
                "method": "tools/call",
                "params": {
                    "name": "computer_annotate",
                    "arguments": {
                        "shapes": [
                            {"kind": "circle", "x": 200, "y": 300, "label": "Step 1"},
                            {"kind": "point", "x": 450, "y": 500, "label": "Step 2"},
                        ],
                    },
                },
            }
        )
        act_click = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "computer_act",
                    "arguments": {"verb": "click", "x": 500, "y": 400},
                },
            }
        )
        act_key = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "computer_act",
                    "arguments": {"verb": "key", "key": "return"},
                },
            }
        )
        act_hotkey = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "computer_act",
                    "arguments": {"verb": "hotkey", "keys": ["cmd", "c"]},
                },
            }
        )
        decide = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "computer_decide",
                    "arguments": {"instruction": "copy"},
                },
            }
        )
        set_mode = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "computer_set_mode",
                    "arguments": {"mode": "guide"},
                },
            }
        )
        bad_mode = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 9,
                "method": "tools/call",
                "params": {
                    "name": "computer_set_mode",
                    "arguments": {"mode": "nonexistent"},
                },
            }
        )
        stop = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "computer_stop",
                    "arguments": {"reason": "done"},
                },
            }
        )
        return obs, guide, ann, ann_batch, act_click, act_key, act_hotkey, decide, set_mode, bad_mode, stop

    obs, guide, ann, ann_batch, act_click, act_key, act_hotkey, decide, set_mode, bad_mode, stop = asyncio.run(_run())

    assert obs["result"]["isError"] is False
    assert "structuredContent" not in obs["result"]
    assert len(obs["result"]["content"]) == 2
    obs_data = json.loads(obs["result"]["content"][0]["text"])
    assert obs_data["mode"] == "drive"
    assert "display_id" in obs_data
    assert "generation_id" in obs_data
    assert obs["result"]["content"][1]["type"] == "image"
    assert obs["result"]["content"][1]["mimeType"] == "image/png"
    assert base64.b64decode(obs["result"]["content"][1]["data"]).startswith(b"\x89PNG\r\n\x1a\n")

    assert guide["result"]["isError"] is False
    guide_data = json.loads(guide["result"]["content"][0]["text"])
    assert guide_data["label"] == "Click the Export button"
    assert guide_data["point"] == {"x": 320.0, "y": 180.0}

    assert ann["result"]["isError"] is False
    ann_data = json.loads(ann["result"]["content"][0]["text"])
    assert ann_data["kind"] == "box"
    assert ann_data["label"] == "Submit"
    assert ann_data["point"] == {"x": 150.0, "y": 250.0}

    assert ann_batch["result"]["isError"] is False
    batch_data = json.loads(ann_batch["result"]["content"][0]["text"])
    assert batch_data["count"] == 2
    assert batch_data["truncated"] is False
    assert [a["kind"] for a in batch_data["annotations"]] == ["circle", "point"]

    for resp in (act_click, act_key, act_hotkey):
        assert resp["result"]["isError"] is False
        data = json.loads(resp["result"]["content"][0]["text"])
        assert "action_id" in data
        assert "delivered_via" in data
        assert data["success"] is True

    assert [a.verb for a in driver.executed_actions] == ["click", "press", "hotkey"]
    assert driver.executed_actions[0].point is not None
    assert (driver.executed_actions[0].point.x, driver.executed_actions[0].point.y) == (500.0, 400.0)
    assert driver.executed_actions[1].key == "return"
    assert driver.executed_actions[2].keys == ("cmd", "c")

    assert decide["result"]["isError"] is False
    decide_data = json.loads(decide["result"]["content"][0]["text"])
    assert decide_data["resolved"] is True
    assert decide_data["action"]["verb"] == "hotkey"

    assert set_mode["result"]["isError"] is False
    mode_data = json.loads(set_mode["result"]["content"][0]["text"])
    assert mode_data["previous_mode"] == "drive"
    assert mode_data["mode"] == "guide"

    assert bad_mode["result"]["isError"] is True
    assert "invalid computer mode" in bad_mode["result"]["content"][0]["text"]

    assert stop["result"]["isError"] is False
    stop_data = json.loads(stop["result"]["content"][0]["text"])
    assert stop_data["stopped"] is True
    assert stop_data["modifiers_released"] is True
    assert stop_data["reason"] == "done"


def test_computer_set_mode_blocks_escalation_above_default_guide_ceiling():
    """computer_set_mode blocks escalating above default guide ceiling while allowing downgrades."""
    pc = pytest.importorskip("praisonai.computer")

    driver = pc.MockComputerDriver()
    registry = MCPToolRegistry()
    server = MCPServer(name="test-mode-ceiling", tool_registry=registry)
    register_computer_mcp_tools(server, mode="guide", driver=driver)

    async def _call_mode(target: str, req_id: int):
        resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": "computer_set_mode", "arguments": {"mode": target}},
            }
        )
        return json.loads(resp["result"]["content"][0]["text"])

    async def _run():
        blocked_drive = await _call_mode("drive", 1)
        blocked_act = await _call_mode("act", 2)
        blocked_review = await _call_mode("review", 3)
        down_dry = await _call_mode("dry-run", 4)
        back_guide = await _call_mode("guide", 5)
        return blocked_drive, blocked_act, blocked_review, down_dry, back_guide

    blocked_drive, blocked_act, blocked_review, down_dry, back_guide = asyncio.run(_run())

    for blocked, expected_req in (
        (blocked_drive, "drive"),
        (blocked_act, "drive"),
        (blocked_review, "review"),
    ):
        assert blocked["ok"] is False
        assert blocked["error"] == "mode_escalation_blocked"
        assert blocked["requested_mode"] == expected_req
        assert blocked["mode"] == "guide"
        assert blocked["max_mode"] == "guide"

    assert down_dry["ok"] is True
    assert down_dry["previous_mode"] == "guide"
    assert down_dry["mode"] == "dry-run"

    assert back_guide["ok"] is True
    assert back_guide["previous_mode"] == "dry-run"
    assert back_guide["mode"] == "guide"


def test_computer_set_mode_drive_escalation_requires_host_policy_and_approval():
    """Escalating to drive requires BOTH max_mode='drive' AND mode_approval_cb returning True."""
    pc = pytest.importorskip("praisonai.computer")

    async def _set_mode(server: MCPServer, target: str) -> dict:
        resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "computer_set_mode", "arguments": {"mode": target}},
            }
        )
        return json.loads(resp["result"]["content"][0]["text"])

    # 1. max_mode='drive' without mode_approval_cb -> blocked
    s_no_cb = MCPServer(name="no-cb", tool_registry=MCPToolRegistry())
    register_computer_mcp_tools(
        s_no_cb, mode="guide", driver=pc.MockComputerDriver(), max_mode="drive"
    )
    res_no_cb = asyncio.run(_set_mode(s_no_cb, "drive"))
    assert res_no_cb["ok"] is False
    assert res_no_cb["error"] == "mode_escalation_blocked"
    assert res_no_cb["mode"] == "guide"

    # 2. max_mode='drive' with mode_approval_cb returning False -> blocked
    seen_denied = []
    s_deny = MCPServer(name="deny-cb", tool_registry=MCPToolRegistry())
    register_computer_mcp_tools(
        s_deny,
        mode="review",
        driver=pc.MockComputerDriver(),
        max_mode="drive",
        mode_approval_cb=lambda cur, nxt: (seen_denied.append((cur, nxt)) or False),
    )
    res_deny = asyncio.run(_set_mode(s_deny, "drive"))
    assert res_deny["ok"] is False
    assert res_deny["error"] == "mode_escalation_blocked"
    assert seen_denied == [("review", "drive")]

    # 3. max_mode='guide' even with approving callback -> blocked by ceiling
    s_low_ceiling = MCPServer(name="low-ceiling", tool_registry=MCPToolRegistry())
    register_computer_mcp_tools(
        s_low_ceiling,
        mode="guide",
        driver=pc.MockComputerDriver(),
        max_mode="guide",
        mode_approval_cb=lambda cur, nxt: True,
    )
    res_low = asyncio.run(_set_mode(s_low_ceiling, "drive"))
    assert res_low["ok"] is False
    assert res_low["error"] == "mode_escalation_blocked"
    assert res_low["max_mode"] == "guide"

    # Any answer other than True -> blocked
    for answer in ("false", "yes", {"approved": False}, 1):
        s_unclear = MCPServer(name="unclear-cb", tool_registry=MCPToolRegistry())
        register_computer_mcp_tools(
            s_unclear,
            mode="guide",
            driver=pc.MockComputerDriver(),
            max_mode="drive",
            mode_approval_cb=lambda cur, nxt, answer=answer: answer,
        )
        assert asyncio.run(_set_mode(s_unclear, "drive"))["ok"] is False

    # 4. max_mode='drive' AND mode_approval_cb returning True -> allowed
    seen_approved = []
    s_allow = MCPServer(name="allow-cb", tool_registry=MCPToolRegistry())
    register_computer_mcp_tools(
        s_allow,
        mode="guide",
        driver=pc.MockComputerDriver(),
        max_mode="drive",
        mode_approval_cb=lambda cur, nxt: (seen_approved.append((cur, nxt)) or True),
    )
    res_allow = asyncio.run(_set_mode(s_allow, "drive"))
    assert res_allow["ok"] is True
    assert res_allow["previous_mode"] == "guide"
    assert res_allow["mode"] == "drive"
    assert seen_approved == [("guide", "drive")]


def test_computer_act_schema_and_dispatch_for_drag_scroll_and_key_press():
    """computer_act exposes drag/scroll params and normalizes key/key_press -> press."""
    pc = pytest.importorskip("praisonai.computer")

    driver = pc.MockComputerDriver()
    registry = MCPToolRegistry()
    server = MCPServer(name="test-computer-drag-scroll", tool_registry=registry)
    register_computer_mcp_tools(server, mode="drive", driver=driver)

    schemas = {schema["name"]: schema for schema in registry.list_schemas()}
    act_props = schemas["computer_act"]["inputSchema"]["properties"]
    for field_name in ("end_x", "end_y", "delta_x", "delta_y"):
        assert field_name in act_props

    async def _run():
        drag_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "computer_act",
                    "arguments": {
                        "verb": "drag",
                        "x": 100,
                        "y": 200,
                        "end_x": 600,
                        "end_y": 700,
                    },
                },
            }
        )
        scroll_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "computer_act",
                    "arguments": {
                        "verb": "scroll",
                        "x": 500,
                        "y": 500,
                        "delta_x": 10,
                        "delta_y": -120,
                    },
                },
            }
        )
        keypress_resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "computer_act",
                    "arguments": {"verb": "key_press", "key": "escape"},
                },
            }
        )
        return drag_resp, scroll_resp, keypress_resp

    drag_resp, scroll_resp, keypress_resp = asyncio.run(_run())
    for resp in (drag_resp, scroll_resp, keypress_resp):
        assert resp["result"]["isError"] is False
        assert json.loads(resp["result"]["content"][0]["text"])["success"] is True

    assert [a.verb for a in driver.executed_actions] == ["drag", "scroll", "press"]
    drag_act, scroll_act, press_act = driver.executed_actions
    assert drag_act.point is not None and (drag_act.point.x, drag_act.point.y) == (100.0, 200.0)
    assert drag_act.end_point is not None and (drag_act.end_point.x, drag_act.end_point.y) == (600.0, 700.0)
    assert (scroll_act.delta_x, scroll_act.delta_y) == (10, -120)
    assert press_act.key == "escape"


def test_computer_set_mode_invokes_backend_set_mode_for_preemption_lifecycle():
    """computer_set_mode calls ComputerTools.set_mode so preemption monitor starts/stops."""
    pc = pytest.importorskip("praisonai.computer")

    lifecycle: list[str] = []

    class _HookDriver:
        def register_physical_input_hook(self, cb):
            lifecycle.append("started")
            return lambda: lifecycle.append("stopped")

        def release_all_modifiers(self):
            pass

        def frontmost_app(self):
            return (1, "App")

        def is_secure_input_active(self):
            return False

    registry = MCPToolRegistry()
    server = MCPServer(name="test-mode-lifecycle", tool_registry=registry)
    register_computer_mcp_tools(
        server,
        mode="guide",
        driver=_HookDriver(),
        max_mode="drive",
        mode_approval_cb=lambda cur, nxt: True,
    )

    async def _set_mode(target: str, req_id: int) -> dict:
        resp = await server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": "computer_set_mode", "arguments": {"mode": target}},
            }
        )
        return json.loads(resp["result"]["content"][0]["text"])

    up = asyncio.run(_set_mode("drive", 1))
    assert up["ok"] is True
    assert up["mode"] == "drive"
    assert lifecycle == ["started"]

    down = asyncio.run(_set_mode("guide", 2))
    assert down["ok"] is True
    assert down["mode"] == "guide"
    assert lifecycle == ["started", "stopped"]
