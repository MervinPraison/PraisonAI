"""Tests for the built-in ``local`` (terminal) channel.

Covers registry registration, capability declaration, the stdin→agent→stdout
turn loop, EOF exit, and ``deliver="local:local"`` routing through the shared
DeliveryRouter — the continuity/delivery infrastructure the local channel joins
just like every remote channel.
"""

import asyncio
import io
import sys

import pytest

from praisonai_bot.bots import _registry as R
from praisonai_bot.bots import LocalBot


class _FakeStdin:
    """Minimal stdin stub: yields queued lines then EOF ("")."""

    def __init__(self, lines):
        self._lines = list(lines)

    def readline(self):
        return self._lines.pop(0) if self._lines else ""

    def isatty(self):
        return False


class _Agent:
    name = "assistant"


def test_local_is_a_builtin_platform():
    reg = R.BotPlatformRegistry()
    assert "local" in reg.list_names()
    assert reg.resolve("local") is LocalBot


def test_local_capabilities_are_tty_honest():
    caps = LocalBot.default_capabilities()
    assert caps.supports_edit is False
    assert caps.accepts_webhooks is False
    assert caps.needs_rate_limit is False


def test_local_is_token_free_and_not_supervised():
    bot = LocalBot()
    assert bot.platform == "local"
    # No transport to reconnect — the read loop must not be supervised.
    assert bot.supervised_inbound is False
    # Shares the standard session manager seam like every built-in adapter.
    assert hasattr(bot, "_session")


def test_local_turn_loop_and_eof(monkeypatch):
    """A line of input is routed to the agent and the reply hits stdout."""
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdin", _FakeStdin(["hello\n"]))
    monkeypatch.setattr(sys, "stdout", out)

    bot = LocalBot(prompt="you> ")
    bot.set_agent(_Agent())

    async def _fake_chat(agent, user_id, content, **kwargs):
        return f"echo:{content}"

    bot._session.chat = _fake_chat

    asyncio.run(asyncio.wait_for(bot.start(), timeout=5))

    printed = out.getvalue()
    assert "echo:hello" in printed
    assert "you> " in printed
    # EOF ended the session cleanly.
    assert bot.is_running is False


def test_local_turn_streams_todos_before_final_reply():
    from praisonai_bot.bots._streaming import StreamingConfig, StreamingMode
    from praisonaiagents.streaming.events import StreamEvent, StreamEventType

    out = io.StringIO()
    bot = LocalBot(stdout=out)
    bot.set_agent(_Agent())
    bot.configure_streaming(StreamingConfig(mode=StreamingMode.PROGRESS, min_interval=0))

    async def chat(agent, user_id, content, **kwargs):
        await kwargs["stream_callback"](
            StreamEvent(type=StreamEventType.TODO_UPDATED, metadata={"todos": [
                {"task": "Gather", "status": "completed"},
            ]})
        )
        return "final reply"

    bot._session.chat = chat
    asyncio.run(bot._handle_line("hello"))
    assert "Gather" in out.getvalue()
    assert out.getvalue().count("final reply") == 1
    assert out.getvalue().index("Gather") < out.getvalue().index("final reply")


def test_local_turn_hides_todos_when_disabled():
    from praisonai_bot.bots._streaming import StreamingConfig, StreamingMode
    from praisonaiagents.streaming.events import StreamEvent, StreamEventType

    out = io.StringIO()
    bot = LocalBot(stdout=out)
    bot.set_agent(_Agent())
    bot.configure_streaming(StreamingConfig(mode=StreamingMode.PROGRESS, show_todos=False))

    async def chat(agent, user_id, content, **kwargs):
        await kwargs["stream_callback"](StreamEvent(
            type=StreamEventType.TODO_UPDATED,
            metadata={"todos": [{"task": "hidden step", "status": "pending"}]},
        ))
        return "final reply"

    bot._session.chat = chat
    asyncio.run(bot._handle_line("hello"))
    assert "hidden step" not in out.getvalue()
    assert out.getvalue().count("final reply") == 1


def test_cancelled_local_turn_discards_pending_progress():
    from praisonai_bot.bots._streaming import StreamingConfig, StreamingMode
    from praisonaiagents.streaming.events import StreamEvent, StreamEventType

    out = io.StringIO()
    bot = LocalBot(stdout=out)
    bot.set_agent(_Agent())
    bot.configure_streaming(StreamingConfig(mode=StreamingMode.PROGRESS, min_interval=60))

    async def chat(agent, user_id, content, **kwargs):
        callback = kwargs["stream_callback"]
        await callback(StreamEvent(type=StreamEventType.TODO_UPDATED, metadata={
            "todos": [{"task": "first", "status": "pending"}],
        }))
        await asyncio.sleep(0)
        await callback(StreamEvent(type=StreamEventType.TODO_UPDATED, metadata={
            "todos": [{"task": "late", "status": "pending"}],
        }))
        raise asyncio.CancelledError()

    bot._session.chat = chat
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(bot._handle_line("hello"))
    assert "first" in out.getvalue()
    assert "late" not in out.getvalue()


def test_deliver_local_routes_through_router(monkeypatch):
    """``deliver="local:local"`` resolves and writes to stdout via the router."""
    from praisonai_bot.bots import BotOS

    botos = BotOS(agent=_Agent(), platforms=["local"])
    assert "local" in botos.list_bots()

    bot = botos.get_bot("local")
    bot._adapter = bot._build_adapter()

    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)

    ok = asyncio.run(
        botos._delivery_router.deliver("local:local", "proactive-ping")
    )
    assert ok is True
    assert "proactive-ping" in out.getvalue()


def test_send_message_raises_on_write_failure(monkeypatch):
    """A failed stdout write must propagate so the router records a failure."""

    class _BrokenStdout:
        def write(self, _):
            raise OSError("stdout closed")

        def flush(self):
            pass

    bot = LocalBot()
    monkeypatch.setattr(sys, "stdout", _BrokenStdout())

    with pytest.raises(OSError):
        asyncio.run(bot.send_message("local", "hi"))


def test_deliver_local_reports_failure_on_broken_stdout(monkeypatch):
    """The DeliveryRouter must return False when the terminal write fails."""
    from praisonai_bot.bots import BotOS

    botos = BotOS(agent=_Agent(), platforms=["local"])
    bot = botos.get_bot("local")
    bot._adapter = bot._build_adapter()

    class _BrokenStdout:
        def write(self, _):
            raise OSError("stdout closed")

        def flush(self):
            pass

    monkeypatch.setattr(sys, "stdout", _BrokenStdout())

    ok = asyncio.run(
        botos._delivery_router.deliver("local:local", "proactive-ping")
    )
    assert ok is False


def test_shutdown_does_not_block_on_pending_stdin_read():
    """Cancelling ``start()`` mid-read must not hang: the executor is abandoned.

    A blocking ``readline()`` cannot be interrupted, so we verify that
    ``start()`` cancels promptly and ``stop()`` tears the read executor down
    without waiting on the in-flight worker.
    """
    import threading

    release = threading.Event()

    class _BlockingStdin:
        def readline(self):
            release.wait(5)  # simulate a terminal with no input yet
            return ""

        def isatty(self):
            return False

    async def _scenario():
        bot = LocalBot()
        import sys as _sys

        original = _sys.stdin
        _sys.stdin = _BlockingStdin()
        try:
            task = asyncio.ensure_future(bot.start())
            await asyncio.sleep(0.05)  # let the read enter the executor
            task.cancel()
            # Must complete promptly despite the worker still blocked in read.
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=2)
            assert bot.is_running is False
            assert bot._read_executor is None
        finally:
            release.set()
            _sys.stdin = original

    asyncio.run(_scenario())


def test_injected_streams_drive_a_turn_without_touching_sys():
    """``stdin``/``stdout`` kwargs give an offline, credential-free harness:
    the real hook → session → send path runs and the reply is assertable,
    with the process streams left untouched (Issue #5744)."""
    real_out = sys.stdout
    out = io.StringIO()
    bot = LocalBot(prompt="you> ", stdin=io.StringIO("hello\n/help\n"), stdout=out)
    bot.set_agent(_Agent())
    sent = []

    async def _fake_chat(agent, user_id, content, **kwargs):
        sent.append((user_id, content, kwargs.get("chat_id")))
        return f"echo:{content}"

    bot._session.chat = _fake_chat

    asyncio.run(asyncio.wait_for(bot.start(), timeout=5))

    printed = out.getvalue()
    assert "echo:hello" in printed
    assert "/help" not in [c for _, c, _ in sent]  # commands bypass the agent
    assert sent == [("local-operator", "hello", "local")]
    assert sys.stdout is real_out
    assert bot.is_running is False


def test_falsy_injected_streams_are_still_used():
    """An empty buffer (``len() == 0``) is falsy but must not fall back to
    the process streams."""

    class _FalsyOut(io.StringIO):
        def __len__(self):
            return 0

    class _FalsyIn(_FakeStdin):
        def __len__(self):
            return 0

    real_out = sys.stdout
    out = _FalsyOut()
    bot = LocalBot(stdin=_FalsyIn(["hi\n"]), stdout=out)
    bot.set_agent(_Agent())

    async def _fake_chat(agent, user_id, content, **kwargs):
        return f"echo:{content}"

    bot._session.chat = _fake_chat
    asyncio.run(asyncio.wait_for(bot.start(), timeout=5))

    assert "echo:hi" in out.getvalue()
    assert sys.stdout is real_out
