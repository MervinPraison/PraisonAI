"""The CLI can read retained history after a schedule leaves the store."""

import json

import pytest
from praisonaiagents.scheduler import ScheduleRunner
from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
from praisonaiagents.tools import schedule_tools
from typer.testing import CliRunner

from praisonai.cli.commands.schedule import app


@pytest.fixture
def open_store(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def reopen():
        return ConfigYamlScheduleStore(config_path=str(tmp_path / "config.yaml"))

    monkeypatch.setattr(schedule_tools, "_get_store", reopen)
    return reopen


def test_runs_after_one_shot_retirement(open_store):
    cli = CliRunner()
    added = cli.invoke(app, ["add", "brief", "-s", "hourly", "-m", "report", "--once"])
    assert added.exit_code == 0, added.output
    store = open_store()
    job = store.get_by_name("brief")
    ScheduleRunner(store).mark_run(job, result="ready", delivered=True)
    assert open_store().get(job.id) is None

    result = cli.invoke(app, ["runs", job.id, "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == [store.get_history(job_id=job.id)[0].to_dict()]
    result = cli.invoke(app, ["runs", "brief"])
    assert result.exit_code == 0, result.output
    assert "Runs for 'brief' (1):" in result.output
    assert "[succeeded]" in result.output
    assert open_store().list() == []


def test_runs_does_not_mix_jobs_when_a_name_is_reused(open_store):
    cli = CliRunner()
    ids = []
    for reply in ("first", "second"):
        added = cli.invoke(app, ["add", "brief", "-s", "hourly", "-m", "report"])
        assert added.exit_code == 0, added.output
        store = open_store()
        job = store.get_by_name("brief")
        ids.append(job.id)
        ScheduleRunner(store).mark_run(job, result=reply)
        result = cli.invoke(app, ["runs", "brief", "--json"])
        assert [r["result"] for r in json.loads(result.output)] == [reply]
        removed = cli.invoke(app, ["remove", job.id, "--yes"])
        assert removed.exit_code == 0, removed.output

    ambiguous = cli.invoke(app, ["runs", "brief", "--limit", "1"])
    assert ambiguous.exit_code == 1
    assert all(job_id in ambiguous.output for job_id in ids)
    result = cli.invoke(app, ["runs", ids[0], "--json"])
    assert [r["result"] for r in json.loads(result.output)] == ["first"]
    assert cli.invoke(app, ["runs", "missing"]).exit_code == 1


def test_retired_id_takes_precedence_over_a_live_name(open_store):
    cli = CliRunner()
    store = open_store()
    store.log_run(job_id="old-id", job_name="retired", status="succeeded", result="old")
    added = cli.invoke(app, ["add", "old-id", "-s", "hourly", "-m", "report"])
    assert added.exit_code == 0, added.output
    result = cli.invoke(app, ["runs", "old-id", "--json"])
    assert [r["result"] for r in json.loads(result.output)] == ["old"]


def test_retired_name_resolves_the_id_before_limiting_its_runs(open_store):
    store = open_store()
    store.log_run(job_id="one", job_name="brief", status="succeeded", result="earlier")
    store.log_run(job_id="one", status="succeeded", result="latest")
    store.log_run(job_id="other", job_name="other", status="failed")
    result = CliRunner().invoke(app, ["runs", "brief", "--limit", "1", "--json"])
    assert [r["result"] for r in json.loads(result.output)] == ["latest"]


@pytest.mark.parametrize("name", [" ", "\t"])
def test_runs_matches_legacy_whitespace_names(open_store, name):
    cli = CliRunner()
    added = cli.invoke(app, ["add", name, "-s", "hourly", "-m", "report"])
    assert added.exit_code == 0, added.output
    store = open_store()
    job = store.get_by_name(name)
    assert job is not None
    ScheduleRunner(store).mark_run(job, result="ready")

    result = cli.invoke(app, ["runs", name, "--json"])
    assert result.exit_code == 0, result.output
    assert [row["job_id"] for row in json.loads(result.output)] == [job.id]

    assert store.remove(job.id)
    result = cli.invoke(app, ["runs", name, "--json"])
    assert result.exit_code == 0, result.output
    assert [row["job_id"] for row in json.loads(result.output)] == [job.id]


def test_incomplete_history_cannot_select_unrelated_runs(open_store, tmp_path):
    (tmp_path / "run_history.yaml").write_text(
        "- {job_name: brief, job_id: null}\n"
        "- {job_name: other, job_id: other-id, result: unrelated}\n"
        "- {job_name: legacy}\n"
        "- {job_id: nameless-id, result: unrelated}\n"
    )
    for ident in ("brief", "legacy", ""):
        result = CliRunner().invoke(app, ["runs", ident, "--json"])
        assert result.exit_code == 1
        assert "unrelated" not in result.output


def test_history_unavailable_is_a_cli_error(open_store, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("history unavailable")

    for read in (None, unavailable):
        monkeypatch.setattr(ConfigYamlScheduleStore, "get_history", read)
        result = CliRunner().invoke(app, ["runs", "brief"])
        assert isinstance(result.exception, SystemExit)
        assert result.exit_code == 1
        assert "history" in result.output.lower()
