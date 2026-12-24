"""An approval prompt is printed where the person who answers can see it."""

import io
import sys

import pytest

from praisonaiagents.approval.backends import prompt_on_terminal


class _Stream(io.StringIO):
    def __init__(self, terminal):
        super().__init__()
        self.isatty = lambda: terminal


@pytest.mark.parametrize("stdin, stdout, real_stdout, real_stderr, used", [
    (True, False, True, True, "real_stdout"),
    (True, False, False, True, "real_stderr"),  # stdout goes to a file or pipe
    (True, True, True, True, "stdout"),  # also a wrapper such as patch_stdout
    (True, False, False, False, "stdout"),
    (False, False, True, True, "stdout"),  # nobody answers on a terminal
])
def test_where_a_prompt_is_printed(monkeypatch, stdin, stdout, real_stdout, real_stderr, used):
    streams = {"stdout": _Stream(stdout), "real_stdout": _Stream(real_stdout), "real_stderr": _Stream(real_stderr)}
    monkeypatch.setattr(sys, "stdin", _Stream(stdin))
    monkeypatch.setattr(sys, "stdout", streams["stdout"])
    monkeypatch.setattr(sys, "__stdout__", streams["real_stdout"])
    monkeypatch.setattr(sys, "__stderr__", streams["real_stderr"])
    with prompt_on_terminal():
        print("allow?")
    assert [name for name, stream in streams.items() if stream.getvalue()] == [used]
    assert sys.stdout is streams["stdout"]


def test_a_missing_stream_is_left_alone(monkeypatch):
    for name in ("stdin", "stdout", "__stdout__", "__stderr__"):
        monkeypatch.setattr(sys, name, None)
    with prompt_on_terminal():
        assert sys.stdout is None
