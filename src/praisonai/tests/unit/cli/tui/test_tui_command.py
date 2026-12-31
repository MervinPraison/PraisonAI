"""``praisonai tui`` starts the app, and a message typed there gets an answer."""
import asyncio

import pytest

pytest.importorskip("textual")

from typer.testing import CliRunner

from praisonai.cli.features.tui import app as tui_app
from praisonai_code.cli.app import app
from praisonai_code.cli.features.queue import QueueConfig
from praisonai_code.cli.session import UnifiedSessionStore
from praisonaiagents import Agent


def test_tui_command_starts_the_app(monkeypatch):
    started = []
    monkeypatch.setattr(
        tui_app.TUIApp, "run", lambda self: started.append((self.session_id, self.model)))

    result = CliRunner().invoke(app, ["tui", "--session", "s1", "--model", "m1"])

    assert result.exit_code == 0, result.output
    assert started == [("s1", "m1")]


def test_tui_command_forwards_agent_and_tool_flags(monkeypatch, tmp_path):
    monkeypatch.setattr(
        tui_app, "get_session_store", lambda: UnifiedSessionStore(tmp_path / "sessions")
    )
    started = []
    monkeypatch.setattr(
        tui_app.TUIApp,
        "run",
        lambda self: started.append(
            (self.agent_config.get("name"), self.enable_acp, self.enable_lsp)
        ),
    )
    agent_file = tmp_path / "agent.yaml"
    agent_file.write_text("name: Reviewer\n", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["tui", "--agent", str(agent_file), "--no-acp", "--no-lsp"],
    )

    assert result.exit_code == 0, result.output
    assert started == [("Reviewer", False, False)]


def test_tui_command_names_what_is_missing(monkeypatch):
    monkeypatch.setattr(tui_app, "TEXTUAL_AVAILABLE", False)
    result = CliRunner().invoke(app, ["tui"])
    assert result.exit_code == 1
    assert "pip install textual" in result.output

    def no_wrapper(name):
        raise ImportError("Install the full wrapper: pip install praisonai") from ImportError("no x")

    monkeypatch.setattr("praisonai_code._wrapper_bridge.import_wrapper_module", no_wrapper)
    result = CliRunner().invoke(app, ["tui"])
    assert result.exit_code == 1
    assert "Textual" not in result.output
    assert "pip install praisonai" in result.output and "Reason: no x" in result.output


def test_messages_are_answered_saved_and_remembered(monkeypatch, tmp_path):
    store = UnifiedSessionStore(tmp_path / "sessions")
    monkeypatch.setattr(tui_app, "get_session_store", lambda: store)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.chdir(tmp_path)
    seen = []

    async def achat(self, prompt, *args, **kwargs):
        seen.append((prompt, [m["content"] for m in self.chat_history]))
        if prompt == "raises":
            raise RuntimeError("no budget")
        if prompt == "fails":
            self._last_error = RuntimeError("wrong key")
            return None
        return f"answer to {prompt}"

    monkeypatch.setattr(Agent, "achat", achat)
    monkeypatch.setattr(Agent, "chat", lambda self, prompt, **k: seen.append("asked twice"))

    async def talk():
        tui = tui_app.TUIApp(
            session_id="talk-1", enable_acp=False, enable_lsp=False,
            queue_config=QueueConfig(enable_persistence=False))
        async with tui.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            chat = tui.screen.query_one("#chat-widget")
            for text in ("one", "two", "raises", "fails"):
                shown = len(chat.messages)
                tui.screen.post_message(tui.screen.MessageSubmitted(text))
                for _ in range(100):
                    await pilot.pause(0.1)
                    if len(chat.messages) == shown + 2 and tui._current_run_id is None:
                        break
            shown = [m.content for m in chat.messages if m.role != "system"]
            return shown, [m["content"] for m in store.load("talk-1").messages]

    shown, saved = asyncio.run(talk())

    assert shown == ["one", "answer to one", "two", "answer to two",
                     "raises", "Error: no budget", "fails", "Error: wrong key"]
    assert saved == ["one", "answer to one", "two", "answer to two", "raises", "fails"]
    assert seen[:2] == [("one", []), ("two", ["one", "answer to one"])]
    assert [prompt for prompt, _ in seen] == ["one", "two", "raises", "fails"]


def test_file_popup_finds_files(tmp_path):
    from praisonai_code.cli.features.tui.widgets.file_popup import FilePopupWidget

    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "alpha.py").write_text("")
    popup = FilePopupWidget(root_dir=str(folder))
    popup._update_list()
    assert [f.path for f in popup._files] == ["alpha.py"]


def test_a_cancelled_message_leaves_the_app_ready(monkeypatch, tmp_path):
    monkeypatch.setattr(tui_app, "get_session_store", lambda: UnifiedSessionStore(tmp_path / "sessions"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.chdir(tmp_path)

    async def achat(self, prompt, *args, **kwargs):
        await asyncio.sleep(0.5 if prompt == "slow" else 0)
        return f"answer to {prompt}"

    monkeypatch.setattr(Agent, "achat", achat)

    async def talk():
        tui = tui_app.TUIApp(session_id="c-1", enable_acp=False, enable_lsp=False,
                             queue_config=QueueConfig(enable_persistence=False))
        async with tui.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            chat = tui.screen.query_one("#chat-widget")
            tui.screen.post_message(tui.screen.MessageSubmitted("slow"))
            for _ in range(50):
                await pilot.pause(0.05)
                if tui._current_run_id:
                    break
            await tui.action_cancel()
            assert tui._current_run_id is None
            await pilot.pause(0.8)
            tui.screen.post_message(tui.screen.MessageSubmitted("next"))
            for _ in range(100):
                await pilot.pause(0.05)
                if len(chat.messages) == 5 and tui._current_run_id is None:
                    break
            return [m.content for m in chat.messages if m.role != "system"]

    assert asyncio.run(talk()) == ["slow", "Cancelled.", "next", "answer to next"]
