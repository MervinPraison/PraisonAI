"""Reading the end of a file and searching it, through the three context stores."""

import json

import pytest

from praisonai.context.artifact_store import FileSystemArtifactStore
from praisonai.context.history_store import HistoryStore
from praisonai.context.terminal_logger import TerminalLogger
from praisonaiagents.context.artifacts import ArtifactRef


def _artifact(tmp_path, data):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    path = tmp_path / "artifact.txt"
    path.write_bytes(data)
    return store, ArtifactRef(path=str(path), summary="", size_bytes=len(data))


def _terminal(tmp_path, data):
    terminal = TerminalLogger(base_dir=str(tmp_path))
    terminal._get_log_path("r1", "a1").write_bytes(data)
    return terminal


def _history(tmp_path, data):
    history = HistoryStore(base_dir=str(tmp_path))
    history._get_history_path("r1", "a1").write_bytes(data)
    return history


def _artifact_tail(tmp_path, data, lines):
    store, ref = _artifact(tmp_path, data)
    return store.tail(ref, lines=lines)


def _terminal_tail(tmp_path, data, lines):
    return _terminal(tmp_path, data).tail_session("a1", "r1", lines=lines)


def _found(matches):
    return [
        (m.line_number, m.line_content, m.context_before, m.context_after)
        for m in matches
    ]


@pytest.mark.parametrize("tail", [_artifact_tail, _terminal_tail])
@pytest.mark.parametrize(
    "data, lines, expected",
    [
        (b"one\ntwo\nthree\n", 2, "two\nthree"),
        (b"one\ntwo\nthree", 2, "two\nthree"),
        (b"", 5, ""),
        (b"head\n" + b"x" * 9000 + b"\n", 1, "x" * 9000),
        (b"one\ntwo\n", 10, "one\ntwo"),
        (b"one\r\ntwo\r\nthree\r\n", 2, "two\nthree"),
        (b"x" * 8190 + b"\r\nend\r\n", 2, "x" * 8190 + "\nend"),
        (b"one\ntwo\n", 0, ""),
        (b"x\n" * 10000, 0, ""),
        (b"one\ntwo\n", -1, ""),
    ],
    ids=[
        "final-newline", "no-final-newline", "empty", "long-line", "more-than-there-are",
        "crlf", "crlf-across-chunks", "zero", "zero-large-file", "negative",
    ],
)
def test_tail(tmp_path, tail, data, lines, expected):
    assert tail(tmp_path, data, lines) == expected


@pytest.mark.parametrize("tail", [_artifact_tail, _terminal_tail])
def test_tail_keeps_a_character_split_across_chunks(tmp_path, tail):
    # The three bytes of the check mark straddle the last 8192-byte chunk.
    line = "b" * 10 + "\u2713" + "c" * 8190
    assert tail(tmp_path, (line + "\n").encode("utf-8"), 1) == line


def test_artifact_grep_first_and_last_line(tmp_path):
    store, ref = _artifact(tmp_path, b"hit a\r\nb\nc\nhit d")
    assert _found(store.grep(ref, "HIT", context_lines=1)) == [
        (1, "hit a", [], ["b"]),
        (4, "hit d", ["c"], []),
    ]
    assert _found(store.grep(ref, "hit", max_matches=1)) == [(1, "hit a", [], ["b", "c"])]


def test_artifact_grep_searches_the_line_with_its_newline(tmp_path):
    store, ref = _artifact(tmp_path, b"one\ntwo\n")
    assert [m.line_number for m in store.grep(ref, r"one\n")] == [1]


def test_artifact_grep_bad_pattern_and_bad_bytes(tmp_path):
    store, ref = _artifact(tmp_path, b"\xff(\n")
    with pytest.raises(ValueError, match="Invalid regex pattern"):
        store.grep(ref, "(")
    assert [m.line_content for m in store.grep(ref, "\\(")] == ["\ufffd("]


def test_terminal_grep_first_and_last_line(tmp_path):
    terminal = _terminal(tmp_path, b"hit a\r\nb\nc\nd\nhit e")
    assert _found(terminal.grep_session("HIT", "a1", "r1")) == [
        (1, "hit a", [], ["b", "c"]),
        (5, "hit e", ["c", "d"], []),
    ]
    assert len(terminal.grep_session("hit", "a1", "r1", max_matches=1)) == 1


def test_terminal_grep_line_endings_bad_pattern_and_bad_bytes(tmp_path):
    terminal = _terminal(tmp_path, b"10%\r100%\r\n\xff(\n")
    # A bare CR is not a line break, and the CRLF is not searched.
    assert [m.line_content for m in terminal.grep_session(r"100%$", "a1", "r1")] == ["10%\r100%"]
    assert terminal.grep_session(r"\n", "a1", "r1") == []
    assert [m.line_content for m in terminal.grep_session("(", "a1", "r1")] == ["\ufffd("]


def test_history_grep(tmp_path):
    lines = [
        json.dumps({"role": "user", "content": "hit ("}),
        "hit, not json",
        json.dumps({"role": "hit", "content": ["hit"]}),
        json.dumps({"role": "user", "content": "hit last"}),
    ]
    history = _history(tmp_path, ("\n".join(lines) + "\n").encode("utf-8"))

    assert _found(history.grep("HIT", "a1", "r1", context_lines=1)) == [
        (1, lines[0], [], [lines[1]]),
        (4, lines[3], [lines[2]], []),
    ]
    assert _found(history.grep("hit", "a1", "r1", max_matches=1)) == [(1, lines[0], [], [])]
    assert [m.line_number for m in history.grep("(", "a1", "r1")] == [1]
    assert history.grep("role", "a1", "r1") == []


def test_history_grep_raises_on_bytes_that_are_not_utf8(tmp_path):
    history = _history(tmp_path, b"\xff\n")
    with pytest.raises(UnicodeDecodeError):
        history.grep("x", "a1", "r1")
