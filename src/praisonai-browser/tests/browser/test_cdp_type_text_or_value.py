"""The browser TYPE action accepts aliases and requires nonempty text."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonai_browser.agent import BrowserAgent
from praisonai_browser.cdp_agent import CDPBrowserAgent, CDPPageState
from praisonai_browser.playwright_agent import PlaywrightBrowserAgent


@pytest.mark.asyncio
@pytest.mark.parametrize("fields, expected", [
    ({"value": "first", "text": "alias"}, "first"),
    ({"value": "", "text": "alias"}, "alias"),
    ({"text": "alias"}, "alias"),
    ({"value": "first"}, "first"),
])
async def test_browser_type_accepts_value_and_text_aliases(fields, expected):
    action = {"action": "type", "selector": "#name", **fields}
    cdp = CDPBrowserAgent(port=0, record_session=False)
    cdp._send = AsyncMock(return_value={"result": {"value": True}})
    playwright = PlaywrightBrowserAgent()
    playwright.page = SimpleNamespace(fill=AsyncMock())

    assert await cdp._execute_action(action) == {"success": True}
    keys = [
        call.args[1]["text"] for call in cdp._send.await_args_list
        if call.args[0] == "Input.dispatchKeyEvent"
    ]
    assert "".join(keys) == expected
    assert await playwright._execute_action(action) == {"success": True}
    playwright.page.fill.assert_awaited_once_with("#name", expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [
    {}, {"value": ""}, {"text": ""}, {"value": "", "text": ""},
    {"value": 123}, {"text": {}},
])
async def test_browser_type_rejects_missing_empty_or_nonstring_text(fields):
    action = {"action": "type", "selector": "#name", **fields}
    cdp = CDPBrowserAgent(port=0, record_session=False)
    cdp._send = AsyncMock()
    playwright = PlaywrightBrowserAgent()
    playwright.page = SimpleNamespace(fill=AsyncMock())

    for browser in (cdp, playwright):
        result = await browser._execute_action(action)
        assert result["success"] is False
        assert "nonempty" in result["error"]
    cdp._send.assert_not_awaited()
    playwright.page.fill.assert_not_awaited()


def _mock_model_action(monkeypatch, payload):
    monkeypatch.setattr(BrowserAgent, "_process_observation_dict", lambda self, observation: payload.copy())


@pytest.mark.asyncio
@pytest.mark.parametrize("fields, expected", [
    ({"text": ""}, None),
    ({"value": "", "text": "alias"}, "alias"),
    ({"value": "alternate", "text": "alias"}, "alias"),
])
async def test_playwright_run_preserves_text_alias_compatibility(monkeypatch, fields, expected):
    _mock_model_action(monkeypatch, {"action": "type", "selector": "#name", **fields})
    browser = PlaywrightBrowserAgent(max_steps=1)
    browser.page = SimpleNamespace(goto=AsyncMock(), fill=AsyncMock())
    browser._launch = AsyncMock()
    browser._get_page_state = AsyncMock(return_value=SimpleNamespace(url="about:blank", title="", elements=[]))

    await browser.run("Enter name", start_url="about:blank")

    if expected is None:
        browser.page.fill.assert_not_awaited()
    else:
        browser.page.fill.assert_awaited_once_with("#name", expected)


@pytest.mark.asyncio
async def test_cdp_run_does_not_retry_invalid_type_on_another_selector(monkeypatch):
    _mock_model_action(monkeypatch, {"action": "type", "selector": "#name", "text": "", "thought": "other field"})
    browser = CDPBrowserAgent(port=0, record_session=False, max_steps=1, max_retries=1)
    browser._connect_to_page = AsyncMock(return_value="about:blank")
    browser._require_initial_document = AsyncMock()
    browser._get_page_state = AsyncMock(return_value=CDPPageState(
        url="about:blank", title="", elements=[{"text": "other field", "selector": "#other"}], viewport={},
    ))
    browser._send = AsyncMock()

    await browser.run("Enter name", start_url="about:blank")

    browser._send.assert_not_awaited()
    assert browser._action_history[-1]["selector"] == "#name"
    assert browser._action_history[-1]["success"] is False
    assert browser._total_retries == 0


@pytest.mark.asyncio
async def test_playwright_run_reports_rejected_type_before_planning_submit(monkeypatch):
    observations = []
    submitted = []
    form = {"value": "stale"}

    def plan(_agent, observation):
        observations.append(observation)
        step = observation["step_number"]
        if step == 0:
            return {"action": "type", "selector": "#name", "value": ""}
        if step == 1 and observation.get("last_action_error"):
            return {"action": "clear_input", "selector": "#name"}
        if step == 3:
            return {"action": "done", "done": True}
        return {"action": "submit"}

    async def fill(selector, value):
        assert selector == "#name"
        form["value"] = value

    async def press(key):
        assert key == "Enter"
        submitted.append(form["value"])

    monkeypatch.setattr(BrowserAgent, "_process_observation_dict", plan)
    browser = PlaywrightBrowserAgent(max_steps=4)
    browser.page = SimpleNamespace(
        goto=AsyncMock(), fill=AsyncMock(side_effect=fill),
        keyboard=SimpleNamespace(press=AsyncMock(side_effect=press)),
        wait_for_load_state=AsyncMock(), screenshot=AsyncMock(),
    )
    browser._launch = AsyncMock()
    browser._get_page_state = AsyncMock(return_value=SimpleNamespace(url="about:blank", title="", elements=[]))

    result = await browser.run("Clear the field and submit", start_url="about:blank")

    assert result["success"] is True
    assert "nonempty" in observations[1].get("last_action_error", "")
    assert "last_action_error" not in observations[2]
    browser.page.fill.assert_awaited_once_with("#name", "")
    assert submitted == [""]
