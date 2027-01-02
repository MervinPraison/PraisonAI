"""`schedule list` / `schedule runs` print headers with the real OutputController (#7634)."""

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner


class _FakeStore:
    def __init__(self, jobs, records):
        self._jobs = jobs
        self._records = records

    def list(self):
        return list(self._jobs)

    def get(self, ident):
        return next((j for j in self._jobs if j.id == ident), None)

    def get_by_name(self, name):
        return next((j for j in self._jobs if j.name == name), None)

    def get_history(self, job_id=None, limit=200):
        return [r for r in self._records if r.job_id == job_id][:limit]


@pytest.fixture
def cli(monkeypatch):
    import praisonaiagents.tools.schedule_tools as tools
    from praisonai.cli.commands import schedule as schedule_mod
    from praisonai.cli.output.console import OutputController, OutputMode

    job = SimpleNamespace(
        id="abc123", name="nightly", enabled=True, last_run_at=None, message="hi", agent_id=None,
        schedule=SimpleNamespace(kind="cron", cron_expr="0 2 * * *"),
    )
    record = SimpleNamespace(
        job_id="abc123", timestamp=1_765_000_000, status="succeeded",
        duration=1.5, delivered=True, error=None,
    )
    monkeypatch.setattr(tools, "_get_store", lambda: _FakeStore([job], [record]))
    monkeypatch.setattr(schedule_mod, "_run_schedule", lambda args: 0)

    state = {"mode": OutputMode.TEXT}
    monkeypatch.setattr(
        schedule_mod, "get_output_controller",
        lambda: OutputController(mode=state["mode"], no_color=True),
    )
    return schedule_mod.app, state


def test_schedule_list_prints_store_jobs(cli):
    app, _ = cli
    result = CliRunner().invoke(app, ["list"])
    assert result.exit_code == 0, result.output
    assert "Store schedules (1):" in result.output
    assert "[store] nightly" in result.output


def test_schedule_runs_prints_history(cli):
    app, _ = cli
    result = CliRunner().invoke(app, ["runs", "nightly"])
    assert result.exit_code == 0, result.output
    assert "Runs for 'nightly' (1):" in result.output
    assert "[succeeded]" in result.output


def test_schedule_list_header_silent_in_quiet_mode(cli):
    from praisonai.cli.output.console import OutputMode

    app, state = cli
    state["mode"] = OutputMode.QUIET
    result = CliRunner().invoke(app, ["list"])
    assert result.exit_code == 0, result.output
    assert "Store schedules" not in result.output


def test_schedule_describe_prints_store_header_and_keeps_json(cli):
    app, _ = cli
    runner = CliRunner()
    result = runner.invoke(app, ["describe", "nightly"])
    assert result.exit_code == 0, result.output
    assert "Schedule 'nightly' [store]" in result.output

    result = runner.invoke(app, ["describe", "nightly", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["id"] == "abc123"


def test_schedule_describe_shows_the_tool_limits_of_a_job(cli):
    from praisonaiagents.tools import schedule_tools

    app, _ = cli
    result = CliRunner().invoke(app, ["describe", "nightly"])
    assert "tool limits" not in result.output
    schedule_tools._get_store().get("abc123").tool_policy = {"allow_tools": ["lookup"]}
    result = CliRunner().invoke(app, ["describe", "nightly"])
    assert 'tool limits: {"allow_tools": ["lookup"]}' in result.output
    result = CliRunner().invoke(app, ["describe", "nightly", "--json"])
    assert json.loads(result.output)["tool_policy"] == {"allow_tools": ["lookup"]}
