"""The schedule commands report a change that could not be saved, without a traceback."""
import pytest
from typer.testing import CliRunner

from praisonai.cli.commands.schedule import app
from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore
from praisonaiagents.scheduler.models import Schedule, ScheduleJob
from praisonaiagents.tools import schedule_tools


@pytest.mark.parametrize("args", [
    ["pause", "job"], ["resume", "paused"], ["update", "job", "--message", "new"],
    ["remove", "job", "--yes"], ["delete", "job", "--yes"],
], ids=lambda args: args[0])
def test_a_failed_save_is_an_error_message(tmp_path, monkeypatch, args):
    store = ConfigYamlScheduleStore(config_path=str(tmp_path / "config.yaml"))
    for name in ("job", "paused"):
        store.add(ScheduleJob(name=name, message="hi", enabled=name == "job",
                              schedule=Schedule(kind="every", every_seconds=60)))
    monkeypatch.setattr(schedule_tools, "_get_store", lambda: store)
    monkeypatch.setattr(store, "_save", lambda: False)

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 1
    assert "Could not save the change" in result.output
    assert isinstance(result.exception, SystemExit)
