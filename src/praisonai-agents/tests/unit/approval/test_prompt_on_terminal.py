"""An approval prompt is printed where the person who answers can see it."""

import contextlib
import io
import sys
import threading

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


def _on_a_terminal(monkeypatch):
    real, captured = _Stream(True), _Stream(False)
    monkeypatch.setattr(sys, "stdin", _Stream(True))
    monkeypatch.setattr(sys, "stdout", real)
    monkeypatch.setattr(sys, "__stdout__", real)
    return real, captured


def _open_prompt(answer):
    shown = threading.Event()

    def ask():
        with prompt_on_terminal():
            print("allow?")
            shown.set()
            answer.wait(10)
            print("thanks")

    thread = threading.Thread(target=ask)
    thread.start()
    assert shown.wait(10)
    return thread


def test_an_answer_after_the_capture_ended_leaves_stdout_alone(monkeypatch):
    real, captured = _on_a_terminal(monkeypatch)
    answer = threading.Event()
    with contextlib.redirect_stdout(captured):
        thread = _open_prompt(answer)
    answer.set()
    thread.join(10)
    assert sys.stdout is real
    print("later output")
    assert real.getvalue() == "allow?\nthanks\nlater output\n" and captured.getvalue() == ""


def test_only_the_prompt_leaves_the_capture(monkeypatch):
    real, captured = _on_a_terminal(monkeypatch)
    answer, inner = threading.Event(), _Stream(False)
    with contextlib.redirect_stdout(captured):
        thread = _open_prompt(answer)
        print("program output")
        with contextlib.redirect_stdout(inner):
            answer.set()
            thread.join(10)
        print("more output")
    assert sys.stdout is real
    assert real.getvalue() == "allow?\n"  # the inner capture took the rest
    assert captured.getvalue() == "program output\nmore output\n"


def test_a_program_without_stdout_can_print_while_a_prompt_is_open(monkeypatch):
    real, _ = _on_a_terminal(monkeypatch)
    monkeypatch.setattr(sys, "stdout", None)
    answer = threading.Event()
    thread = _open_prompt(answer)
    print("nowhere to go")
    answer.set()
    thread.join(10)
    assert sys.stdout is None and real.getvalue() == "allow?\nthanks\n"
