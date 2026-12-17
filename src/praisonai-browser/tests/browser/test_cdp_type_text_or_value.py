"""CDP type must honour ``text`` as well as ``value`` (and fail when both empty)."""
from unittest.mock import AsyncMock

import pytest

from praisonai_browser.cdp_agent import CDPBrowserAgent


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
