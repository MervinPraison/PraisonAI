"""`praisonai chat --context-*` and `/context` reach the context manager of the chat."""

import json

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import chat
from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig

# About 60 % of what gpt-4o-mini can take.
LONG_TALK = [
    {"role": role, "content": f"{role} {i} " + "word " * 1000}
    for i in range(30) for role in ("user", "assistant")
]


@pytest.fixture(autouse=True)
def no_settings_from_outside(monkeypatch, tmp_path):
    import os

    for name in list(os.environ):
        if name.startswith("PRAISONAI_CONTEXT_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)


def _chat(monkeypatch, *args):
    """Run the command with the chat itself replaced; return (result, its configuration)."""
    seen = []

    class FakeTUI:
        execution_failed = False

        def __init__(self, config):
            seen.append(config)

        def run(self):
            pass

    monkeypatch.setattr("praisonai_code.llm.credentials.ensure_configured_or_onboard",
                        lambda model=None, interactive=True: model)
    monkeypatch.setattr("praisonai_code.cli.interactive.async_tui.AsyncTUI", FakeTUI)
    monkeypatch.setattr("praisonai_code.cli.utils.stdin.resolve_cli_input", lambda prompt: prompt)
    result = CliRunner().invoke(chat.app, ["--model", "gpt-4o-mini", *args], env={"COLUMNS": "200"})
    return result, (seen[0] if seen else None)


@pytest.mark.parametrize("args, field, value", [
    (["--context-auto-compact"], "auto_compact", True),
    (["--no-context-auto-compact"], "auto_compact", False),
    (["--context-strategy", "truncate"], "strategy", "truncate"),
    (["--context-threshold", "0.5"], "compact_threshold", 0.5),
    (["--context-output-reserve", "16000"], "output_reserve", 16000),
    (["--context-monitor"], "monitor_enabled", True),
    (["--context-monitor-path", "Debug/C.json"], "monitor_path", "Debug/C.json"),
    (["--context-monitor-path", "x"], "monitor_enabled", True),
    (["--context-monitor-format", "json"], "monitor_format", "json"),
    (["--context-monitor-frequency", "overflow"], "monitor_frequency", "overflow"),
    (["--context-redact"], "redact_sensitive", True),
    (["--no-context-redact"], "redact_sensitive", False),
])
def test_option_reaches_the_context_manager(monkeypatch, args, field, value):
    result, config = _chat(monkeypatch, *args)
    assert result.exit_code == 0, result.output
    assert getattr(AsyncTUI(config)._get_context_manager().config, field) == value


def test_without_options_nothing_is_set(monkeypatch):
    _result, config = _chat(monkeypatch)
    assert config.context_options == {}


@pytest.mark.parametrize("args", [
    ["--context-strategy", "nope"], ["--context-threshold", "2"], ["--context-monitor-format", "xml"],
])
def test_wrong_value_is_refused(monkeypatch, args):
    result, config = _chat(monkeypatch, *args)
    assert result.exit_code == 2 and config is None


def test_show_config_prints_and_starts_no_chat(monkeypatch):
    monkeypatch.setenv("PRAISONAI_CONTEXT_OUTPUT_RESERVE", "9000")
    result, config = _chat(monkeypatch, "--context-show-config", "--context-strategy", "truncate")
    assert result.exit_code == 0 and config is None
    text = " ".join(result.output.split())
    assert "strategy: truncate" in text
    assert "output_reserve: 9,000" in text  # from the environment


def _tui(**options):
    tui = AsyncTUI(AsyncTUIConfig(model="gpt-4o-mini", context_options=options))
    tui._conversation_history = list(LONG_TALK)
    return tui


def test_auto_compact_follows_the_options():
    for options, compacted in [({}, False), ({"compact_threshold": 0.5}, True),
                               ({"compact_threshold": 0.5, "auto_compact": False}, False)]:
        tui = _tui(**options)
        tui._maybe_auto_compact()
        assert (len(tui._conversation_history) < len(LONG_TALK)) is compacted, options


def test_agent_with_context_gets_the_same_settings(monkeypatch):
    seen = {}

    class FakeAgent:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr("praisonaiagents.Agent", FakeAgent)
    options = {"strategy": "truncate", "monitor_enabled": True}
    tui = AsyncTUI(AsyncTUIConfig(model="gpt-4o-mini", context="true", context_options=options,
                                  enable_acp=False, enable_lsp=False))
    tui._get_agent()
    assert seen["context"].strategy.value == "truncate"
    assert seen["context"].monitor_enabled is False  # the chat writes the file


def test_snapshot_after_a_turn_goes_to_the_given_path(tmp_path):
    tui = _tui(monitor_enabled=True, monitor_path="Debug/C.json", monitor_format="json")
    tui._write_context_snapshot()
    snapshot = json.loads((tmp_path / "Debug" / "C.json").read_text())
    assert len(snapshot["history"]) == len(LONG_TALK)


def test_snapshot_only_near_the_limit(tmp_path):
    _tui(monitor_enabled=True, monitor_frequency="overflow")._write_context_snapshot()
    assert not (tmp_path / "context.txt").exists()
    _tui(monitor_enabled=True, monitor_frequency="overflow", compact_threshold=0.5)._write_context_snapshot()
    assert (tmp_path / "context.txt").exists()


def test_no_snapshot_without_the_monitor(tmp_path):
    _tui()._write_context_snapshot()
    assert list(tmp_path.iterdir()) == []


def test_context_command(tmp_path):
    tui = _tui(compact_threshold=0.5)

    def say(command):
        tui._handle_command(command)
        return tui.messages[-1].content

    assert "Context Summary" in say("/context")
    assert "Token Ledger" in say("/context stats")
    say("/context path Debug/C.txt")
    assert "monitoring enabled" in say("/context on")
    tui.config.model = "gpt-4o"  # the settings survive a change of the model
    tui._write_context_snapshot()
    assert (tmp_path / "Debug" / "C.txt").exists()
    assert "via truncate" in say("/context compact --strategy truncate")
    assert len(tui._conversation_history) < len(LONG_TALK)


def test_snapshot_that_cannot_be_written_does_not_end_the_chat(tmp_path):
    (tmp_path / "file").write_text("")
    tui = _tui(monitor_enabled=True, monitor_path="file/c.txt")
    tui._write_context_snapshot()
    assert "Cannot write the snapshot" in tui.messages[-1].content


def test_snapshot_after_a_tool_only(tmp_path):
    from praisonaiagents.streaming.events import StreamEvent, StreamEventEmitter, StreamEventType

    tui = _tui(monitor_enabled=True, monitor_frequency="tool_call")
    agent = type("FakeAgent", (), {"stream_emitter": StreamEventEmitter()})()

    def turn(event_type):
        used, stop = tui._watch_tool_use(agent)
        agent.stream_emitter.emit(StreamEvent(type=event_type))
        stop()
        agent.stream_emitter.emit(StreamEvent(type=StreamEventType.TOOL_CALL_START))  # of another turn
        tui._write_context_snapshot(used_tool=bool(used))
        return (tmp_path / "context.txt").exists()

    assert not turn(StreamEventType.DELTA_TEXT)
    assert turn(StreamEventType.TOOL_CALL_START)
