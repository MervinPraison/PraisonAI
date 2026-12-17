"""CDP type must honour ``text`` as well as ``value`` (and fail when both omitted)."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonai_browser.cdp_agent import CDPBrowserAgent
from praisonai_browser.playwright_agent import PlaywrightBrowserAgent


@pytest.mark.asyncio
async def test_type_accepts_text_alias_and_rejects_empty():
    browser = CDPBrowserAgent(port=0, record_session=False)
    browser._send = AsyncMock(return_value={"result": {"value": True}})

    empty = await browser._execute_action({"action": "type", "selector": "#name"})
    assert empty["success"] is False
    assert "value" in empty["error"]

    with_text = await browser._execute_action(
        {"action": "type", "selector": "#name", "text": "hello"}
    )
    assert with_text["success"] is True
    # Focus + clear insertText + one dispatchKeyEvent per character
    assert browser._send.await_count >= 2 + len("hello")

    browser._send.reset_mock()
    browser._send.return_value = {"result": {"value": True}}
    with_value = await browser._execute_action(
        {"action": "type", "selector": "#name", "value": "ok"}
    )
    assert with_value["success"] is True


@pytest.mark.asyncio
async def test_cdp_type_accepts_explicit_empty_value():
    browser = CDPBrowserAgent(port=0, record_session=False)
    browser._send = AsyncMock(return_value={"result": {"value": True}})

    result = await browser._execute_action(
        {"action": "type", "selector": "#name", "value": "", "text": "ignored"}
    )

    assert result == {"success": True}
    assert browser._send.await_count == 2
    browser._send.assert_awaited_with(
        "Input.dispatchKeyEvent", {"type": "rawKeyDown", "commands": ["SelectAll", "DeleteBackward"]}
    )


@pytest.mark.asyncio
async def test_cdp_type_clear_stops_when_target_does_not_take_focus():
    browser = CDPBrowserAgent(port=0, record_session=False)
    browser._send = AsyncMock(return_value={"result": {"value": False}})

    result = await browser._execute_action(
        {"action": "type", "selector": "#static", "value": ""}
    )

    assert result["success"] is False
    assert "focusable editable" in result["error"]
    assert browser._send.await_count == 1
    expression = browser._send.await_args.args[1]["expression"]
    assert "document.activeElement===el" in expression


@pytest.mark.asyncio
@pytest.mark.parametrize("fields, expected", [
    ({"value": "first", "text": "ignored"}, "first"),
    ({"text": "alias"}, "alias"),
    ({"value": "", "text": "ignored"}, ""),
    ({"text": ""}, ""),
    ({}, None),
    ({"value": 123}, None),
])
async def test_playwright_type_preserves_explicit_clear(fields, expected):
    browser = PlaywrightBrowserAgent()
    browser.page = SimpleNamespace(fill=AsyncMock())

    result = await browser._execute_action({"action": "type", "selector": "#name", **fields})

    if expected is None:
        assert result["success"] is False
        browser.page.fill.assert_not_awaited()
    else:
        assert result == {"success": True}
        browser.page.fill.assert_awaited_once_with("#name", expected)
