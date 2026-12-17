"""CDP type must honour ``text`` as well as ``value`` (and fail when both omitted)."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonai_browser.agent import BrowserAgent
from praisonai_browser.cdp_agent import CDPBrowserAgent, CDPPageState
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
@pytest.mark.parametrize("fields", [{"value": ""}, {"text": ""}, {"value": "", "text": ""}])
async def test_cdp_type_accepts_explicit_empty_value(fields):
    browser = CDPBrowserAgent(port=0, record_session=False)
    browser._send = AsyncMock(return_value={"result": {"value": True}})

    result = await browser._execute_action(
        {"action": "type", "selector": "#name", **fields}
    )

    assert result == {"success": True}
    assert browser._send.await_count == 1
    method, params = browser._send.await_args.args
    assert method == "Runtime.evaluate"
    assert params["awaitPromise"] is True
    expression = params["expression"]
    assert "document.querySelector(selector)===el" in expression
    assert "document.activeElement===focusTarget" in expression
    assert expression.index("focusTarget.focus()") < expression.index("beforeinput")
    assert "!el.hasChildNodes()" in expression
    assert expression.index("new InputEvent('input'") < expression.index("new Event('change'")
    assert "return confirmed()" in expression


@pytest.mark.asyncio
async def test_cdp_type_does_not_clear_if_nonempty_text_is_supplied():
    browser = CDPBrowserAgent(port=0, record_session=False)
    browser._send = AsyncMock(return_value={"result": {"value": True}})

    result = await browser._execute_action({"action": "type", "selector": "#name", "value": "", "text": "xy"})

    assert result == {"success": True}
    typed = [call.args[1]["text"] for call in browser._send.await_args_list if call.args[0] == "Input.dispatchKeyEvent"]
    assert typed == ["x", "y"]


@pytest.mark.asyncio
async def test_cdp_type_requires_confirmed_clear():
    browser = CDPBrowserAgent(port=0, record_session=False)
    browser._send = AsyncMock(return_value={"result": {"value": False}})

    result = await browser._execute_action({"action": "type", "selector": "#static", "value": ""})

    assert result["success"] is False
    assert "Could not clear" in result["error"]
    assert browser._send.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("fields, expected", [
    ({"value": "first", "text": "ignored"}, "first"),
    ({"text": "alias"}, "alias"),
    ({"value": "", "text": "alias"}, "alias"),
    ({"value": "", "text": ""}, ""),
    ({"value": "", "text": 123}, None),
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


def _mock_model_action(monkeypatch, payload):
    monkeypatch.setattr(BrowserAgent, "_process_observation_dict", lambda self, observation: payload.copy())


@pytest.mark.asyncio
@pytest.mark.parametrize("fields, expected", [
    ({"text": ""}, ""),
    ({"value": "", "text": "alias"}, "alias"),
    ({"value": "alternate", "text": "alias"}, "alias"),
])
async def test_playwright_run_preserves_text_alias_compatibility(monkeypatch, fields, expected):
    _mock_model_action(monkeypatch, {"action": "type", "selector": "#name", **fields})
    browser = PlaywrightBrowserAgent(max_steps=1)
    browser.page = SimpleNamespace(goto=AsyncMock(), fill=AsyncMock())
    browser._launch = AsyncMock()
    browser._get_page_state = AsyncMock(return_value=SimpleNamespace(url="about:blank", title="", elements=[]))

    await browser.run("Clear name", start_url="about:blank")

    browser.page.fill.assert_awaited_once_with("#name", expected)


@pytest.mark.asyncio
async def test_cdp_run_keeps_failed_clear_bound_to_original_selector(monkeypatch):
    _mock_model_action(monkeypatch, {"action": "type", "selector": "#name", "value": "", "thought": "other field"})
    browser = CDPBrowserAgent(port=0, record_session=False, max_steps=1, max_retries=1)
    browser._connect_to_page = AsyncMock(return_value="about:blank")
    browser._require_initial_document = AsyncMock()
    browser._get_page_state = AsyncMock(return_value=CDPPageState(
        url="about:blank", title="", elements=[{"text": "other field", "selector": "#other"}], viewport={},
    ))
    browser._send = AsyncMock(return_value={"result": {"value": False}})

    await browser.run("Clear name", start_url="about:blank")

    assert browser._send.await_count == 1
    assert browser._action_history[-1]["selector"] == "#name"
    assert browser._action_history[-1]["success"] is False
    assert browser._total_retries == 0
