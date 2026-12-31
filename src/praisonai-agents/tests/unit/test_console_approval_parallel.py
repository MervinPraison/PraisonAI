"""Console approval requests must not compete for the same terminal input."""
import threading
from concurrent.futures import ThreadPoolExecutor

from praisonaiagents.approval.backends import ConsoleBackend


def test_console_prompts_from_distinct_backends_are_serialized(monkeypatch):
    first_entered = threading.Event()
    release_first = threading.Event()
    second_entered = threading.Event()

    def prompt(self, request):
        if request == "first":
            first_entered.set()
            assert release_first.wait(5)
        else:
            second_entered.set()
        return True, "once", None, None

    monkeypatch.setattr(ConsoleBackend, "_prompt_user", prompt)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(ConsoleBackend().request_approval_sync, "first")
        assert first_entered.wait(5)
        second = pool.submit(ConsoleBackend().request_approval_sync, "second")
        try:
            assert not second_entered.wait(0.2)
        finally:
            release_first.set()
        assert first.result(timeout=5).approved
        assert second.result(timeout=5).approved
        assert second_entered.is_set()


def _console_run(monkeypatch, capsys, arguments, answers, diff=None):
    from praisonaiagents.approval import backends
    from praisonaiagents.approval.protocols import ApprovalRequest

    given = iter(answers)
    monkeypatch.setattr("rich.prompt.Prompt.ask", lambda *a, **k: next(given))
    monkeypatch.setenv("COLUMNS", "200")
    request = ApprovalRequest(tool_name="execute_command", arguments=arguments, risk_level="high",
                              context={"diff": diff} if diff else {})
    answer = backends.ConsoleBackend()._prompt_user(request)
    return answer, capsys.readouterr().out


def test_a_long_command_can_be_read_in_full(monkeypatch, capsys):
    command = "echo " + "a" * 4990 + "THE-END"
    answer, shown = _console_run(monkeypatch, capsys, {"command": command}, ["n"])
    assert "(4,002 more characters)" in shown and "view the whole call" in shown
    assert "THE-END" not in shown
    answer, shown = _console_run(monkeypatch, capsys, {"command": command}, ["v", "o"])
    assert "THE-END" in shown.replace("\n", "")
    assert answer[0] is True


def test_the_prompt_shows_control_codes_and_further_lines_as_part_of_the_value(monkeypatch, capsys):
    _, shown = _console_run(monkeypatch, capsys, {"command": "rm x\x1b[2K\rls\n  cwd: /tmp"}, ["n"])
    assert "\x1b[2K" not in shown and "\\x1b[2K\\rls" in shown
    assert "      cwd: /tmp" in shown


def test_a_long_diff_says_how_much_is_missing(monkeypatch, capsys):
    diff = "\n".join(f"+line {i}" for i in range(60)) + "\n"
    _, shown = _console_run(monkeypatch, capsys, {"content": "x"}, ["n"], diff)
    assert "(20 more lines)" in shown and "view the whole call" in shown
    _, shown = _console_run(monkeypatch, capsys, {"content": "x"}, ["v", "n"], diff)
    assert "+line 59" in shown and "content: x" in shown
