"""The plugins and sandbox commands print a mark, not its rich markup."""

import pytest
from praisonai_code.cli.commands import plugins, sandbox
from typer.testing import CliRunner

# Text that rich would read as markup or an emoji code; a name must survive as is.
ODD = "[red]x[:smile:]"

runner = CliRunner()


def _run(app, *args):
    result = runner.invoke(app, list(args), catch_exceptions=False)
    assert result.exit_code == 0, result.output
    assert "[green]" not in result.output
    return result.output


def test_create_install_and_remove(tmp_path, monkeypatch):
    from praisonaiagents.plugins import discovery

    source_dir = tmp_path / ODD
    installed = tmp_path / "installed"
    installed.mkdir()
    monkeypatch.setattr(discovery, "ensure_plugin_dir", lambda: installed)
    monkeypatch.setattr(discovery, "get_default_plugin_dirs", lambda: [installed])

    output = _run(plugins.app, "create", "weather", "--output", str(source_dir))
    assert f"✓ Created plugin: {source_dir / 'weather.py'}" in output

    output = _run(plugins.app, "install", str(source_dir / "weather.py"))
    assert f"to {installed / 'weather.py'}" in output
    assert "✓ Installed '" in output

    output = _run(plugins.app, "remove", "weather", "--force")
    assert f"✓ Removed: {installed / 'weather.py'}" in output


@pytest.mark.parametrize("fails", [False, True])
def test_recreate(monkeypatch, fails):
    def remove(name):
        if fails:
            raise RuntimeError("busy")

    monkeypatch.setattr(sandbox, "_get_sandbox_containers", lambda browser_only=False: [{"name": ODD}])
    monkeypatch.setattr(sandbox, "_remove_container", remove)

    output = _run(sandbox.app, "recreate", "--all", "--force")
    assert "[red]✗" not in output
    expected = f"✗ Failed to remove {ODD}: busy" if fails else f"✓ Removed: {ODD}"
    assert expected in output


def test_add_with_nothing_registered(monkeypatch):
    monkeypatch.setattr(plugins, "_registered_entry_point_names", lambda: set())

    result = runner.invoke(plugins.app, ["add", f"pkg{ODD}", "--dry-run"])

    assert result.exit_code == 1
    assert "[yellow]" not in result.output
    assert f"No new plugins were registered by 'pkg{ODD}'." in result.output
