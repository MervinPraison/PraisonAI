"""The interactive CLI must not run a prompt again once its tools have run."""
import io
from types import SimpleNamespace

import pytest

il = pytest.importorskip(
    "praisonai.cli.legacy.interactive_legacy",
    reason="interactive_legacy requires optional CLI dependencies",
)


@pytest.mark.parametrize("tools_ran", [True, False])
def test_a_failed_stream_is_only_retried_when_no_tool_ran(monkeypatch, tools_ran):
    import praisonaiagents
    from rich.console import Console

    chats = []

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def iter_stream(self, prompt):
            error = RuntimeError("model failed")
            error._praisonai_tools_ran = tools_ran
            raise error
            yield

        def chat(self, prompt, stream=False):
            chats.append(prompt)
            return "answer"

    monkeypatch.setattr(praisonaiagents, "Agent", FakeAgent)
    console = Console(record=True, file=io.StringIO())
    il._process_interactive_prompt(SimpleNamespace(), "pay the bill", [], console)

    assert chats == ([] if tools_ran else ["pay the bill"])
    assert ("model failed" in console.export_text()) is tools_ran


def test_a_partial_reply_is_marked_as_cut_off(monkeypatch):
    import praisonaiagents
    from rich.console import Console

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def iter_stream(self, prompt):
            yield "half an ans"
            raise RuntimeError("model failed")

        def chat(self, prompt, stream=False):
            raise AssertionError("a partial reply must not be asked for again")

    monkeypatch.setattr(praisonaiagents, "Agent", FakeAgent)
    console = Console(record=True, file=io.StringIO())
    il._process_interactive_prompt(SimpleNamespace(), "hello", [], console)

    assert "[The reply was cut off by an error: RuntimeError]" in console.export_text()
