"""AtomCode backend, run against a stand-in ``atomcode`` that prints the events of a real one."""

import asyncio
import json
import os
import shlex
import sys

import pytest

from praisonaiagents.cli_backend.protocols import CliSessionBinding
from praisonai_code.cli_backends.registry import resolve_cli_backend

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in is a shell script")

STARTED = {"type": "run.started", "schema_version": 1, "session_id": "native-1"}
COMPLETED = {"type": "turn.completed", "stop_reason": "Stopped"}


def text(value):
    return {"type": "message.delta", "text": value}


@pytest.fixture(autouse=True)
def _isolate_praisonai_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai_home"))
    monkeypatch.delenv("PRAISONAI_DATA_DIR", raising=False)


@pytest.fixture
def cli(tmp_path):
    """Return ``run(events, exit_code, stderr)``, which sets what the stand-in does, and its calls."""
    program, calls = tmp_path / "atomcode", tmp_path / "calls"
    backend = resolve_cli_backend("atomcode", overrides={"command": str(program)})

    def prepare(*events, exit_code=0, stderr=""):
        output = "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events)
        code = ("import json, os, sys\n"
                f"open({str(calls)!r}, 'a').write(json.dumps([os.getcwd(), sys.argv[1:]]) + '\\n')\n"
                f"sys.stdout.buffer.write({output.encode()!r}); sys.stderr.write({stderr!r}); sys.exit({exit_code})\n")
        (tmp_path / "program.py").write_text(code)
        program.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} "
                           f"{shlex.quote(str(tmp_path / 'program.py'))} \"$@\"\n")
        program.chmod(0o755)
        return backend

    prepare.calls = lambda: [json.loads(line) for line in calls.read_text().splitlines()]
    return prepare


@pytest.mark.asyncio
async def test_the_second_turn_resumes_the_session_that_atomcode_started(cli):
    """The agent passes an id of its own, which AtomCode does not know."""
    backend = cli(STARTED, text("ok"), COMPLETED)
    first = await backend.execute("one", session=CliSessionBinding(session_id="agent-7"))
    second = await backend.execute("two", session=CliSessionBinding(session_id="agent-7", is_resume=True))
    assert [first.session_id, second.session_id] == ["agent-7", "agent-7"]
    (_, first_args), (_, second_args) = cli.calls()
    assert not [arg for arg in first_args if arg.startswith("--resume")]
    assert "--resume=native-1" in second_args


@pytest.mark.asyncio
async def test_the_answer_is_the_last_message(cli):
    tool = [{"type": "tool.started", "id": "1", "name": "bash", "arguments": "{}"},
            {"type": "tool.completed", "id": "1", "content": "x", "is_error": False}]
    answer = "two\u2028lines"  # not escaped in JSON, and a line end for str.splitlines()
    backend = cli(STARTED, text("Let me look."), *tool, text(answer[:4]), text(answer[4:]), COMPLETED)
    result = await backend.execute("hi")
    assert (result.content, result.error, result.session_id) == (answer, None, "native-1")
    assert [(delta.type, delta.content) async for delta in backend.stream("hi")] == [("text", answer)]



@pytest.mark.asyncio
async def test_empty_binding_returns_the_native_session_id(cli):
    result = await cli(STARTED, text("ok"), COMPLETED).execute("hi", session=CliSessionBinding())
    assert result.session_id == "native-1"


@pytest.mark.asyncio
async def test_non_text_deltas_leave_the_answer_intact(cli):
    backend = cli(STARTED, text("alpha"), text(None), text(12), text("beta"), COMPLETED)
    result = await backend.execute("hi")
    assert (result.content, result.error) == ("alphabeta", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code", [0, 2])
@pytest.mark.parametrize("event_type", ["error", "run.failed"])
async def test_explicit_failure_is_not_overridden_by_stopped(cli, exit_code, event_type):
    event = {"type": event_type, "message": "provider failed"}
    backend = cli(STARTED, text("partial"), event, COMPLETED, exit_code=exit_code)
    result = await backend.execute("hi")
    assert (result.content, result.error) == ("", "AtomCode CLI failed: provider failed")
    assert result.metadata["return_code"] == exit_code


@pytest.mark.asyncio
async def test_failure_without_a_message_is_still_a_failure(cli):
    backend = cli(STARTED, {"type": "run.failed", "message": None}, COMPLETED)
    result = await backend.execute("hi")
    assert (result.content, result.error) == ("", "AtomCode CLI failed: run.failed")


@pytest.mark.asyncio
async def test_a_failure_reports_the_error_event(cli):
    """With JSON output AtomCode reports a failure on stdout; stderr only has hints."""
    backend = cli(STARTED, {"type": "error", "message": "HTTP 401: bad key"}, COMPLETED,
                  exit_code=1, stderr="To resume this session, run: ...")
    result = await backend.execute("hi")
    assert (result.content, result.error) == ("", "AtomCode CLI failed: HTTP 401: bad key")
    assert result.metadata["return_code"] == 1
    assert [delta.type async for delta in backend.stream("hi")] == ["error"]


@pytest.mark.asyncio
async def test_exit_code_2_is_a_failure_only_without_a_finished_turn(cli):
    result = await cli(STARTED, text("I may not run that."), COMPLETED, exit_code=2).execute("hi")
    assert (result.content, result.error) == ("I may not run that.", None)
    result = await cli(exit_code=2, stderr="error: unexpected argument").execute("hi")
    assert result.error == "AtomCode CLI failed: error: unexpected argument"


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason, exit_code", [("RateLimited", 0), ("ToolLoopDetected", 1)])
async def test_a_turn_that_did_not_finish_is_a_failure(cli, stop_reason, exit_code):
    """AtomCode exits with 0 after a rate limit, so an empty answer would pass for a success."""
    events = [STARTED, {"type": "turn.completed", "stop_reason": stop_reason}]
    result = await cli(*events, exit_code=exit_code, stderr="To resume this session, run: ...").execute("hi")
    assert result.error == f"AtomCode CLI failed: stop reason {stop_reason}"


@pytest.mark.asyncio
async def test_options_and_folder(cli, tmp_path):
    backend = cli(STARTED, text("ok"), COMPLETED)
    folder = os.path.realpath(tmp_path)
    await backend.execute("-v is a flag", cwd=folder, model="m1", system_prompt="Be brief.", images=["a.png", "b.png"])
    assert cli.calls() == [[folder, [
        "--output-format", "jsonl", "--no-tools", "--model=m1", "--append-system-prompt=Be brief.",
        "--image=a.png", "--image=b.png", "--prompt=-v is a flag"]]]


@pytest.mark.asyncio
@pytest.mark.parametrize("behaviour", ["answer", "silent failure", "timeout"])
async def test_results_do_not_show_the_prompts(cli, monkeypatch, behaviour):
    """Results reach hooks, which only mask a prompt that is an argument of its own."""
    backend = cli(STARTED, text("ok"), COMPLETED) if behaviour == "answer" else cli(exit_code=1)
    if behaviour == "timeout":
        async def expire(process, timeout):
            process.kill()
            await process.wait()
            raise asyncio.TimeoutError
        monkeypatch.setattr("praisonai_code.cli_backends.atomcode.communicate", expire)
    result = await backend.execute("my-secret=1\nmore-secret", system_prompt="a-secret", model="m1")
    assert bool(result.error) == (behaviour != "answer")
    assert "secret" not in repr(result)
    assert result.metadata["command"][-3:] == ["--model=m1", "--append-system-prompt=<redacted>", "--prompt=<redacted>"]


@pytest.mark.asyncio
async def test_prompts_in_replaced_arguments_are_not_shown_either(cli):
    backend = cli(STARTED, text("ok"), COMPLETED)
    backend.config.args = ["--append-system-prompt", "a-secret", "--system-prompt=b-secret", "--output-format", "jsonl"]
    result = await backend.execute("c-secret")
    assert result.metadata["command"][1:] == [
        "--append-system-prompt", "<redacted>", "--system-prompt=<redacted>", "--output-format", "jsonl", "--no-tools",
        "--prompt=<redacted>"]
    assert "a-secret" in cli.calls()[0][1]
