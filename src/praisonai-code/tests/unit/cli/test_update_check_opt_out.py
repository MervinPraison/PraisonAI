"""The background update check reads its opt-out after the command has loaded a ``.env``."""

import pytest
import typer
from typer.testing import CliRunner

from praisonai_code.cli import app as app_module
from praisonai_code.cli.features import self_manage


@pytest.mark.parametrize("opt_out", [True, False])
def test_a_command_that_loads_the_opt_out_starts_no_check(monkeypatch, opt_out):
    monkeypatch.setenv(self_manage.UPDATE_CHECK_ENV, "")
    monkeypatch.setattr(self_manage, "_cache_is_fresh", lambda: False)
    monkeypatch.setattr(self_manage, "read_cached_hint", lambda: None)
    started = []
    monkeypatch.setattr("praisonai_code.cli.utils.detached.spawn_detached_python", started.append)

    cli = typer.Typer()
    cli.callback(invoke_without_command=True)(app_module.main_callback)

    @cli.command("probe")
    def probe():
        assert not started
        if opt_out:  # what a project's .env does
            monkeypatch.setenv(self_manage.UPDATE_CHECK_ENV, "1")

    result = CliRunner().invoke(cli, ["probe"])

    assert result.exit_code == 0, result.output
    assert len(started) == (0 if opt_out else 1)
