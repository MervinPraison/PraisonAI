"""Unit tests for TerminalLogger tail_session, grep_session, and terminal tools."""

import pytest

from praisonai.context.terminal_logger import TerminalLogger, create_terminal_tools


class TestTerminalLoggerTail:
    """Tests for TerminalLogger.tail_session line counting and edge cases."""

    def test_tail_missing_session(self, tmp_path):
        tl = TerminalLogger(base_dir=str(tmp_path))
        assert tl.tail_session(agent_id="a1", run_id="r1", lines=5) == "No terminal session found."
        assert tl.tail_session(agent_id="a1", run_id="r1", lines=0) == "No terminal session found."

    def test_tail_logged_command_exact_line_counts(self, tmp_path):
        tl = TerminalLogger(base_dir=str(tmp_path))
        tl.log_command(
            command="echo hi",
            output="line1\nline2\nline3",
            exit_code=0,
            agent_id="a1",
            run_id="r1",
        )

        # Log entry ends with "=== END ===\n"; final newline must not count as a line.
        assert tl.tail_session("a1", "r1", lines=1) == "=== END ==="
        assert tl.tail_session("a1", "r1", lines=2) == "line3\n=== END ==="
        assert tl.tail_session("a1", "r1", lines=3) == "line2\nline3\n=== END ==="
        assert tl.tail_session("a1", "r1", lines=4) == "line1\nline2\nline3\n=== END ==="

        # Requesting more lines than exist returns all lines without a trailing empty line.
        full = tl.tail_session("a1", "r1", lines=100)
        full_lines = full.split("\n")
        assert len(full_lines) == 8
        assert full_lines[-1] == "=== END ==="
        assert full_lines[1].startswith("=== COMMAND [")
        assert full_lines[2] == "$ echo hi"

    @pytest.mark.parametrize("lines", [0, -1, -10])
    def test_tail_zero_and_negative_lines(self, tmp_path, lines):
        tl = TerminalLogger(base_dir=str(tmp_path))
        tl.log_command("ls", "file1\nfile2", 0, "a1", "r1")
        assert tl.tail_session("a1", "r1", lines=lines) == ""

    def test_tail_empty_file(self, tmp_path):
        tl = TerminalLogger(base_dir=str(tmp_path))
        log_path = tl._get_log_path("r1", "a1")
        log_path.write_bytes(b"")
        assert tl.tail_session("a1", "r1", lines=5) == ""
        assert tl.tail_session("a1", "r1", lines=0) == ""

    @pytest.mark.parametrize("lines", [1, 2, 3, 10])
    @pytest.mark.parametrize(
        "raw_bytes, expected_lines",
        [
            (b"first\nlast\n", ["first", "last"]),
            (b"first\nlast", ["first", "last"]),
            (b"first\n\nlast\n", ["first", "", "last"]),
            (b"first\nlast\n\n", ["first", "last", ""]),
            (b"\n", [""]),
            (b"\n\n", ["", ""]),
            (b"first\r\nlast\r\n", ["first", "last"]),
            (b"first\r\nlast\r\n\r\n", ["first", "last", ""]),
            (b"10%\r50%\r100%\nnext\n", ["10%\r50%\r100%", "next"]),
            (b"first\n" + b"x" * 9000 + b"\nlast\n", ["first", "x" * 9000, "last"]),
            (b"first\n\n" + b"x" * 8191 + b"\n", ["first", "", "x" * 8191]),
            (
                b"header\n" + ("a" * 8190 + "\u2713").encode("utf-8") + b"\nlast\n",
                ["header", "a" * 8190 + "\u2713", "last"],
            ),
            (
                ("b" * 8191 + "\u2713\n").encode("utf-8"),
                ["b" * 8191 + "\u2713"],
            ),
        ],
        ids=[
            "terminated",
            "unterminated",
            "middle-blank",
            "final-blank",
            "blank-only",
            "two-blanks",
            "crlf",
            "crlf-final-blank",
            "bare-cr-progress",
            "multiple-chunks",
            "chunk-boundary-blank",
            "utf8-across-chunk-boundary-tail",
            "utf8-across-chunk-boundary-single-line",
        ],
    )
    def test_tail_exact_lines_and_boundaries(self, tmp_path, raw_bytes, expected_lines, lines):
        tl = TerminalLogger(base_dir=str(tmp_path))
        log_path = tl._get_log_path("r1", "a1")
        log_path.write_bytes(raw_bytes)

        result = tl.tail_session("a1", "r1", lines=lines)
        assert result == "\n".join(expected_lines[-lines:])


class TestTerminalLoggerGrep:
    """Tests for TerminalLogger.grep_session line matching, numbering, and limits."""

    def test_grep_missing_and_empty_session(self, tmp_path):
        tl = TerminalLogger(base_dir=str(tmp_path))
        assert tl.grep_session("error", "a1", "r1") == []

        log_path = tl._get_log_path("r1", "a1")
        log_path.write_bytes(b"")
        assert tl.grep_session("error", "a1", "r1") == []

    @pytest.mark.parametrize(
        "max_matches, expected_count",
        [
            (0, 0),
            (-1, 0),
            (-5, 0),
            (1, 1),
            (3, 3),
            (5, 5),
            (20, 5),
        ],
    )
    def test_grep_max_matches_exact(self, tmp_path, max_matches, expected_count):
        tl = TerminalLogger(base_dir=str(tmp_path))
        log_path = tl._get_log_path("r1", "a1")
        log_path.write_text("\n".join(f"Error {i}" for i in range(5)) + "\n", encoding="utf-8")

        matches = tl.grep_session("Error", "a1", "r1", max_matches=max_matches)
        assert len(matches) == expected_count
        assert [m.line_number for m in matches] == list(range(1, expected_count + 1))

    def test_grep_does_not_match_trailing_newline(self, tmp_path):
        tl = TerminalLogger(base_dir=str(tmp_path))
        log_path = tl._get_log_path("r1", "a1")
        log_path.write_text("alpha\nbeta\ngamma delta\ntrailing \n", encoding="utf-8")

        # \s must not match the line-terminating \n on "alpha" or "beta".
        ws_matches = tl.grep_session(r"\s", "a1", "r1")
        assert [m.line_content for m in ws_matches] == ["gamma delta", "trailing "]
        assert [m.line_number for m in ws_matches] == [3, 4]

        # \s+$ must only match lines with trailing whitespace inside the line.
        trailing_ws = tl.grep_session(r"\s+$", "a1", "r1")
        assert [m.line_content for m in trailing_ws] == ["trailing "]
        assert [m.line_number for m in trailing_ws] == [4]

        # \Z must match the end of the line content without trailing \n.
        end_anchor = tl.grep_session(r"alpha\Z", "a1", "r1")
        assert [m.line_content for m in end_anchor] == ["alpha"]
        assert [m.line_number for m in end_anchor] == [1]

    def test_grep_context_lines_and_line_numbers(self, tmp_path):
        tl = TerminalLogger(base_dir=str(tmp_path))
        log_path = tl._get_log_path("r1", "a1")
        log_path.write_text("L1\nL2\nL3\nL4\nL5\nL6\nL7\n", encoding="utf-8")

        first = tl.grep_session(r"^L1$", "a1", "r1")
        assert len(first) == 1
        assert first[0].line_number == 1
        assert first[0].context_before == []
        assert first[0].context_after == ["L2", "L3"]

        middle = tl.grep_session(r"^L4$", "a1", "r1")
        assert len(middle) == 1
        assert middle[0].line_number == 4
        assert middle[0].context_before == ["L2", "L3"]
        assert middle[0].context_after == ["L5", "L6"]

        last = tl.grep_session(r"^L7$", "a1", "r1")
        assert len(last) == 1
        assert last[0].line_number == 7
        assert last[0].context_before == ["L5", "L6"]
        assert last[0].context_after == []

    def test_grep_agrees_with_tail_on_bare_cr_and_crlf(self, tmp_path):
        tl = TerminalLogger(base_dir=str(tmp_path))
        log_path = tl._get_log_path("r1", "a1")
        log_path.write_bytes(b"10%\r50%\r100%\nERROR found\r\nfinal\r\n")

        matches = tl.grep_session("ERROR", "a1", "r1")
        assert len(matches) == 1
        assert matches[0].line_number == 2
        assert matches[0].line_content == "ERROR found"
        assert matches[0].context_before == ["10%\r50%\r100%"]
        assert matches[0].context_after == ["final"]

        all_matches = tl.grep_session(r".*", "a1", "r1", max_matches=10)
        assert len(all_matches) == 3
        assert tl.tail_session("a1", "r1", lines=3) == "\n".join(
            m.line_content for m in all_matches
        )

    def test_grep_invalid_regex_falls_back_to_literal(self, tmp_path):
        tl = TerminalLogger(base_dir=str(tmp_path))
        log_path = tl._get_log_path("r1", "a1")
        log_path.write_text("value [unclosed here\nother\n", encoding="utf-8")

        matches = tl.grep_session("[unclosed", "a1", "r1")
        assert len(matches) == 1
        assert matches[0].line_number == 1


class TestTerminalLoggerCommandsAndTools:
    """Tests for get_commands edge cases and create_terminal_tools wrappers."""

    def test_get_commands_last_n_edge_cases(self, tmp_path):
        tl = TerminalLogger(base_dir=str(tmp_path))
        tl.log_command("cmd1", "out1", 0, "a1", "r1")
        tl.log_command("cmd2", "out2", 0, "a1", "r1")
        tl.log_command("cmd3", "out3", 1, "a1", "r1")

        assert len(tl.get_commands("a1", "r1", last_n=None)) == 3
        assert [c["command"] for c in tl.get_commands("a1", "r1", last_n=2)] == ["cmd2", "cmd3"]
        assert tl.get_commands("a1", "r1", last_n=0) == []
        assert tl.get_commands("a1", "r1", last_n=-1) == []

    def test_terminal_tools_tail_and_grep(self, tmp_path):
        tl = TerminalLogger(base_dir=str(tmp_path))
        tl.log_command("run_tests", "ERROR: one\nERROR: two\nERROR: three", 1, "a1", "r1")

        terminal_tail, terminal_grep, terminal_commands = create_terminal_tools(terminal_logger=tl)

        assert terminal_tail(agent_id="a1", run_id="r1", lines=1) == "=== END ==="
        assert terminal_tail(agent_id="a1", run_id="r1", lines=0) == ""

        assert "No matches found" in terminal_grep("ERROR", agent_id="a1", run_id="r1", max_matches=0)
        res = terminal_grep("ERROR", agent_id="a1", run_id="r1", max_matches=2)
        assert res.startswith("Found 2 matches:")
        assert "> ERROR: one" in res
        assert "> ERROR: two" in res
        assert "> ERROR: three" not in res

        assert terminal_commands(agent_id="a1", run_id="r1", last_n=0) == "No commands found."

    def test_protocol_conformance_and_storage_id_validation(self, tmp_path):
        from praisonaiagents.context.artifacts import TerminalLoggerProtocol

        tl = TerminalLogger(base_dir=str(tmp_path))
        assert isinstance(tl, TerminalLoggerProtocol)

        with pytest.raises(ValueError):
            tl.tail_session(agent_id="../escape", run_id="r1", lines=0)
        with pytest.raises(ValueError):
            tl.grep_session("err", agent_id="../escape", run_id="r1", max_matches=0)
