"""A command hook that prints a bare JSON value is read as plain output."""

import pytest

from praisonaiagents.hooks import HookEvent, HookRegistry, HookRunner
from praisonaiagents.hooks.events import BeforeToolInput


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return str(tmp_path)


def _run(command, cwd):
    registry = HookRegistry()
    registry.register_command(event=HookEvent.BEFORE_TOOL, command=command)
    runner = HookRunner(registry, cwd=cwd)
    return runner.execute_sync(
        HookEvent.BEFORE_TOOL,
        BeforeToolInput(
            session_id="s",
            cwd=cwd,
            event_name="before_tool",
            timestamp="0",
            tool_name="read_file",
        ),
    )


@pytest.mark.parametrize("output", ["3", "true", "[]", "null"])
def test_clean_exit_with_scalar_output_allows(output, workdir):
    results = _run(f"echo '{output}'", workdir)

    assert not HookRunner.is_blocked(results)
    assert results[0].output.additional_context == output


def test_blocking_exit_with_scalar_output_still_denies(workdir):
    results = _run("echo 3; exit 2", workdir)

    assert HookRunner.is_blocked(results)
    assert results[0].output.reason == "3"


@pytest.mark.parametrize("output", ["3", "[1, 2]"])
def test_parse_scalar_output(output, workdir):
    runner = HookRunner(HookRegistry(), cwd=workdir)

    result = runner._parse_command_output(output, "", 0)

    assert result.decision == "allow"
    assert result.additional_context == output
