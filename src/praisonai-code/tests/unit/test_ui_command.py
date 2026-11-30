import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from praisonai_code.cli.commands.ui import _launch_aiui_app
from praisonai_code.cli.commands.ui import app as ui_app
from typer.testing import CliRunner


def test_launch_aiui_copies_default_app_using_utf8(tmp_path, monkeypatch):
    """Regression test for Windows UnicodeDecodeError when copying
    bundled default_app.py.
    """

    # Create a fake bundled UI app containing UTF-8 characters.
    bundled = tmp_path / "default_app.py"
    expected = '"""Hello — café 😀 中文"""\n'
    bundled.write_text(expected, encoding="utf-8")

    # Redirect ~/.praisonai to our temporary directory.
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    # Pretend the bundled file exists.
    with patch(
        "praisonai_code.cli.commands.ui._resolve_bundled_default_app",
        return_value=bundled,
    ), patch(
        "importlib.util.find_spec",
        return_value=object(),
    ), patch("praisonai_code.cli.commands.ui._run_server") as run_server:
        _launch_aiui_app(
            app_dir="ui",
            default_app_name="ui_chat",
            port=8081,
            host="127.0.0.1",
            app_file=None,
            reload=False,
            ui_name="Chat",
        )

    created = tmp_path / ".praisonai" / "ui" / "app.py"

    run_server.assert_called_once()
    stamp, content = created.read_text(encoding="utf-8").split("\n", 1)
    assert content == expected
    assert stamp == f"# praisonai-default-app sha256={sha256(expected.encode('utf-8')).hexdigest()}"


def test_ui_code_missing_package_prints_install_hint(tmp_path, monkeypatch):
    """`praisonai ui code` exits cleanly with install guidance when aiui-code is absent."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    runner = CliRunner()

    with patch("importlib.util.find_spec", return_value=None):
        result = runner.invoke(ui_app, ["code"])

    assert result.exit_code == 1
    assert "pip install aiui-code" in result.output


def test_ui_code_forwards_flags_to_aiui_code_serve(tmp_path, monkeypatch):
    """`praisonai ui code` delegates to `python -m praisonaiui.cli code serve` via _run_server."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    repo_a = tmp_path / "repo-a"
    repo_b = tmp_path / "repo-b"
    repo_a.mkdir()
    repo_b.mkdir()
    runner = CliRunner()

    with patch("importlib.util.find_spec", return_value=object()), patch(
        "praisonai_code.cli.commands.ui._run_server"
    ) as run_server:
        result = runner.invoke(
            ui_app,
            [
                "code",
                "--workspace",
                str(repo_a),
                "-w",
                str(repo_b),
                "--host",
                "127.0.0.1",
                "--port",
                "9123",
                "--require-auth",
                "--enable-terminal",
            ],
        )

    assert result.exit_code == 0, result.output
    run_server.assert_called_once_with(
        [
            sys.executable,
            "-m",
            "praisonaiui.cli",
            "code",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "9123",
            "--workspace",
            str(repo_a),
            "--workspace",
            str(repo_b),
            "--require-auth",
            "--enable-terminal",
        ]
    )
