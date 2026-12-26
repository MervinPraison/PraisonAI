"""Tools of a managed agent that run inside its compute."""

import inspect
import time

import pytest

pytest.importorskip("praisonai_sandbox")

from praisonai.integrations.managed_local import LocalManagedAgent
from praisonai_sandbox.compute.local import LocalCompute
from praisonaiagents.tools import execute_command, read_file


@pytest.fixture
def agent(tmp_path, monkeypatch):
    # The local compute works in the current folder.
    monkeypatch.chdir(tmp_path)
    return LocalManagedAgent(compute=LocalCompute())


@pytest.fixture
def run(agent):
    return agent._create_compute_bridge_tool("execute_command", execute_command)


def test_a_failing_command_returns_both_streams(run):
    result = run("echo '2 failed, 10 passed'; echo warning >&2; exit 3")
    assert result == "Command failed (exit 3): 2 failed, 10 passed\nwarning"


@pytest.mark.parametrize("command, expected", [
    ("echo only out; exit 1", "Command failed (exit 1): only out"),
    ("echo only err >&2; exit 1", "Command failed (exit 1): only err"),
    ("exit 1", "Command failed (exit 1): "),
    ("echo fine; echo note >&2", "fine\n"),
])
def test_an_empty_stream_adds_nothing(run, command, expected):
    assert run(command) == expected


def test_timeout_is_honoured(run):
    start = time.monotonic()
    result = run("exec sleep 20", timeout=1)
    assert time.monotonic() - start < 10
    assert result.startswith("Command failed")


def test_only_a_given_timeout_reaches_the_provider(agent, run):
    seen = []

    async def execute(instance_id, command, **kwargs):
        seen.append(kwargs)
        return {"stdout": "", "stderr": "", "exit_code": 0}

    agent._compute.execute = execute
    run("true")
    run("true", timeout=600)
    assert seen == [{}, {"timeout": 600}]


def test_the_wait_is_longer_than_the_command(agent, run, monkeypatch):
    waits = []

    def run_sync(coro, **kwargs):
        coro.close()
        waits.append(kwargs)
        return {"stdout": "", "stderr": "", "exit_code": 0}

    agent._compute_instance_id = "known"
    monkeypatch.setattr("praisonai._async_bridge.run_sync", run_sync)
    for timeout in (600, None, 0, -1):
        run("true", timeout=timeout)
    assert waits == [{"timeout": 630}, {}, {}, {}]


@pytest.mark.parametrize("error, text", [
    (RuntimeError("boom"), "boom"),
    (TimeoutError(), "TimeoutError"),
])
def test_an_error_of_the_provider_is_named(agent, run, error, text):
    async def execute(instance_id, command, **kwargs):
        raise error

    agent._compute.execute = execute
    assert run("true") == f"Compute execution error: {text}"


def test_cwd_and_env(run, tmp_path):
    folder = tmp_path / "a b"
    folder.mkdir()
    result = run('echo "$PWD|$A"', cwd=str(folder), env={"A": "x y'; echo no; '$HOME"})
    assert result == f"{folder}|x y'; echo no; '$HOME\n"


def test_nothing_runs_when_the_folder_is_missing(run, tmp_path):
    result = run(f"true; touch {tmp_path}/ran", cwd=str(tmp_path / "missing"))
    assert result.startswith("Command failed (exit 1)")
    assert not (tmp_path / "ran").exists()


def test_home_folder(run, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "a b").mkdir()
    assert run("pwd", cwd="~") == f"{tmp_path}\n"
    assert run("pwd", cwd="~/a b") == f"{tmp_path}/a b\n"
    assert run("pwd", cwd="~/a b", env={"HOME": "/"}) == f"{tmp_path}/a b\n"


def test_a_folder_that_starts_with_a_dash(run, tmp_path):
    (tmp_path / "-x").mkdir()
    assert run("pwd", cwd="-x") == f"{tmp_path}/-x\n"
    assert run("pwd", cwd="-P").startswith("Command failed (exit 1)")


def test_a_bad_variable_name_is_refused(run, tmp_path):
    result = run("true", env={f"A=1; touch {tmp_path}/ran; B": "1"})
    assert result.startswith("Error: Invalid environment variable name")
    assert not (tmp_path / "ran").exists()


def test_the_model_is_offered_only_what_the_compute_can_do(run):
    assert run.__name__ == "execute_command"
    assert list(inspect.signature(run).parameters) == ["command", "cwd", "timeout", "env"]


def test_a_failing_file_tool_uses_the_same_text(agent, tmp_path):
    read = agent._create_compute_bridge_tool("read_file", read_file)
    result = read(str(tmp_path / "missing"))
    assert result.startswith("Command failed (exit 1): cat: ")
