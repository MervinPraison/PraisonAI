"""Tests verifying visual/behavioral parity between sync and async display functions."""

import asyncio
import io
import logging
from collections import deque

import pytest
from rich.console import Console

from praisonaiagents import main


def _capture(fn):
    buf = io.StringIO()
    console = Console(file=buf, width=100, force_terminal=True, color_system="truecolor")
    fn(console)
    return buf.getvalue()


def _render_panel(panel):
    buf = io.StringIO()
    console = Console(file=buf, width=100, force_terminal=True, color_system="truecolor")
    console.print(panel)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _isolate_display_state(monkeypatch):
    """Keep callback registries and error_logs clean across tests."""
    monkeypatch.setattr(main, "sync_display_callbacks", {})
    monkeypatch.setattr(main, "async_display_callbacks", {})
    monkeypatch.setattr(main, "error_logs", deque(maxlen=main.MAX_ERROR_LOGS))


# ---------------------------------------------------------------------------
# interaction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("markdown", [True, False])
def test_adisplay_interaction_basic_args_matches_sync_output(markdown):
    sync_out = _capture(
        lambda c: main.display_interaction("What is 2+2?", "4", markdown=markdown, generation_time=0.8, console=c)
    )
    async_out = _capture(
        lambda c: asyncio.run(
            main.adisplay_interaction("What is 2+2?", "4", markdown=markdown, generation_time=0.8, console=c)
        )
    )
    assert async_out == sync_out
    assert "📝" in async_out
    assert "Response (0.8s)" in async_out


@pytest.mark.parametrize("markdown", [True, False])
def test_adisplay_interaction_matches_sync_output(markdown):
    kwargs = dict(
        markdown=markdown,
        generation_time=1.25,
        task_description="Summarize the report",
        metrics={"tokens_in": 12, "tokens_out": 34, "cost": 0.0015, "model": "gpt-4o-mini"},
    )
    sync_out = _capture(lambda c: main.display_interaction("full prompt", "All **done**.", console=c, **kwargs))
    async_out = _capture(
        lambda c: asyncio.run(main.adisplay_interaction("full prompt", "All **done**.", console=c, **kwargs))
    )
    assert async_out == sync_out
    assert "Response (1.2s)" in async_out
    assert "Summarize the report" in async_out


def test_adisplay_interaction_skips_empty_response():
    seen = []

    async def cb(**kw):
        await asyncio.sleep(0)
        seen.append(kw)

    main.register_display_callback("interaction", cb, is_async=True)
    sync_out = _capture(lambda c: main.display_interaction("prompt", "   ", console=c))
    async_out = _capture(lambda c: asyncio.run(main.adisplay_interaction("prompt", "   ", console=c)))
    assert sync_out == ""
    assert async_out == ""
    assert seen == []


def test_adisplay_interaction_answer_follows_and_list_message():
    msg = [{"type": "text", "text": "Look at this"}]
    sync_out = _capture(
        lambda c: main.display_interaction(
            msg, "Final answer", console=c, _display_prefix="step 1", _answer_follows=True
        )
    )
    async_out = _capture(
        lambda c: asyncio.run(
            main.adisplay_interaction(
                msg, "Final answer", console=c, _display_prefix="step 1", _answer_follows=True
            )
        )
    )
    assert async_out == sync_out
    assert "Reasoning" in async_out


# ---------------------------------------------------------------------------
# tool_call
# ---------------------------------------------------------------------------


def test_adisplay_tool_call_legacy_matches_sync_output():
    sync_out = _capture(lambda c: main.display_tool_call("calling search", console=c))
    async_out = _capture(lambda c: asyncio.run(main.adisplay_tool_call("calling search", console=c)))
    assert async_out == sync_out
    assert "▸" in async_out


@pytest.mark.parametrize("success", [True, False])
def test_adisplay_tool_call_structured_matches_sync_output(success):
    kwargs = dict(
        tool_name="search",
        tool_input={"query": "praisonai", "limit": 5},
        tool_output="3 results",
        elapsed_time=0.42,
        success=success,
        agent_name="Researcher",
    )
    sync_out = _capture(lambda c: main.display_tool_call("search", console=c, **kwargs))
    async_out = _capture(lambda c: asyncio.run(main.adisplay_tool_call("search", console=c, **kwargs)))
    assert async_out == sync_out


def test_adisplay_tool_call_console_none_is_silent_like_sync(capsys):
    seen = []

    async def cb(**kw):
        await asyncio.sleep(0)
        seen.append(kw)

    main.register_display_callback("tool_call", cb, is_async=True)
    main.display_tool_call("silent call", console=None)
    asyncio.run(main.adisplay_tool_call("silent call", console=None))
    assert capsys.readouterr().out == ""
    assert len(seen) == 1
    assert seen[0]["message"] == "silent call"


def test_adisplay_tool_call_notify_false_skips_callbacks():
    seen = []

    async def cb(**kw):
        await asyncio.sleep(0)
        seen.append(kw)

    main.register_display_callback("tool_call", cb, is_async=True)
    out = _capture(lambda c: asyncio.run(main.adisplay_tool_call("quiet", console=c, notify=False)))
    assert "quiet" in out
    assert seen == []


# ---------------------------------------------------------------------------
# error
# ---------------------------------------------------------------------------


def test_adisplay_error_matches_sync_output():
    sync_out = _capture(lambda c: main.display_error("something broke", console=c))
    async_out = _capture(lambda c: asyncio.run(main.adisplay_error("something broke", console=c)))
    assert async_out == sync_out
    assert "⚠ Error" in async_out
    assert list(main.error_logs) == ["something broke", "something broke"]


def test_adisplay_error_ignores_shutdown_errors_like_sync():
    seen = []

    async def cb(**kw):
        await asyncio.sleep(0)
        seen.append(kw)

    main.register_display_callback("error", cb, is_async=True)
    msg = "cannot schedule new futures after shutdown"
    sync_out = _capture(lambda c: main.display_error(msg, console=c))
    async_out = _capture(lambda c: asyncio.run(main.adisplay_error(msg, console=c)))
    assert sync_out == ""
    assert async_out == ""
    assert list(main.error_logs) == []
    assert seen == []


def test_adisplay_error_suppressed_context_still_awaits_callback():
    seen = []

    async def cb(message):
        await asyncio.sleep(0)
        seen.append(message)

    main.register_display_callback("error", cb, is_async=True)
    with main.suppress_agent_display_errors(True):
        out = _capture(lambda c: asyncio.run(main.adisplay_error("hidden failure", console=c)))
    assert out == ""
    assert seen == ["hidden failure"]
    assert list(main.error_logs) == ["hidden failure"]


# ---------------------------------------------------------------------------
# generating
# ---------------------------------------------------------------------------


def test_adisplay_generating_matches_sync_panel(monkeypatch):
    monkeypatch.setattr(main.time, "time", lambda: 105.25)
    sync_panel = main.display_generating("streaming **tokens**", start_time=100.0)
    async_panel = asyncio.run(main.adisplay_generating("streaming **tokens**", start_time=100.0))
    assert async_panel.border_style == sync_panel.border_style == main.PRAISON_COLORS["response"]
    assert async_panel.title == sync_panel.title == "Generating... 5.2s"
    assert _render_panel(async_panel) == _render_panel(sync_panel)


def test_adisplay_generating_empty_returns_none():
    assert main.display_generating("  ") is None
    assert asyncio.run(main.adisplay_generating("  ")) is None


# ---------------------------------------------------------------------------
# self_reflection & instruction
# ---------------------------------------------------------------------------


def test_adisplay_self_reflection_matches_sync_output():
    sync_out = _capture(lambda c: main.display_self_reflection("think deeper", console=c))
    async_out = _capture(lambda c: asyncio.run(main.adisplay_self_reflection("think deeper", console=c)))
    assert async_out == sync_out


def test_adisplay_instruction_matches_sync_output(monkeypatch):
    logger = main.get_logger()
    monkeypatch.setattr(logger, "getEffectiveLevel", lambda: logging.DEBUG)
    kwargs = dict(agent_name="Coder", agent_role="Engineer", agent_tools=["read_file"])
    sync_out = _capture(lambda c: main.display_instruction("write tests", console=c, **kwargs))
    async_out = _capture(lambda c: asyncio.run(main.adisplay_instruction("write tests", console=c, **kwargs)))
    assert async_out == sync_out


# ---------------------------------------------------------------------------
# async & sync callbacks awaited properly across all adisplay_* functions
# ---------------------------------------------------------------------------


def test_all_adisplay_functions_await_async_and_run_sync_callbacks(monkeypatch):
    monkeypatch.setattr(main.time, "time", lambda: 202.0)
    events = []

    def make_pair(name):
        def sync_cb(**kw):
            events.append(("sync", name, kw))

        async def async_cb(**kw):
            await asyncio.sleep(0)
            events.append(("async", name, kw))

        main.register_display_callback(name, sync_cb, is_async=False)
        main.register_display_callback(name, async_cb, is_async=True)

    for event_name in ("interaction", "self_reflection", "instruction", "tool_call", "error", "generating"):
        make_pair(event_name)

    async def _run_all():
        buf = io.StringIO()
        c = Console(file=buf, width=100, force_terminal=True)
        await main.adisplay_interaction(
            "secret context prompt",
            "final answer",
            console=c,
            task_description="short task",
            metrics={"tokens_in": 1, "tokens_out": 2},
        )
        await main.adisplay_self_reflection("reflect", console=c)
        await main.adisplay_instruction("instruct", console=c, agent_name="A")
        await main.adisplay_tool_call(
            "call", console=c, tool_name="calc", tool_input={"x": 1}, tool_output="2", elapsed_time=0.1, agent_name="A"
        )
        await main.adisplay_error("err msg", console=c)
        await main.adisplay_generating("chunk", start_time=200.0)

    asyncio.run(_run_all())

    seen_pairs = [(kind, name) for kind, name, _ in events]
    for event_name in ("interaction", "self_reflection", "instruction", "tool_call", "error", "generating"):
        assert ("sync", event_name) in seen_pairs
        assert ("async", event_name) in seen_pairs

    by_key = {(kind, name): kw for kind, name, kw in events}
    assert by_key[("async", "interaction")]["message"] == "secret context prompt"
    assert by_key[("async", "interaction")]["metrics"] == {"tokens_in": 1, "tokens_out": 2}
    assert by_key[("async", "tool_call")]["tool_name"] == "calc"
    assert by_key[("async", "tool_call")]["agent_name"] == "A"
    assert by_key[("async", "error")]["message"] == "err msg"
    assert by_key[("async", "generating")]["elapsed_time"] == "2.0s"
