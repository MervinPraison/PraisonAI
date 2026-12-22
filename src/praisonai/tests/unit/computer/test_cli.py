"""Deterministic unit tests for praisonai.computer.cli."""

from __future__ import annotations

import ast
import inspect
import json
import os
import re
import shutil
import socket
import sys
import urllib.request
from pathlib import Path
from typing import Any, List
import pytest

import praisonai.cli.commands.computer as comp_cli
from praisonai.cli.commands.computer import (
    app,
    collect_doctor_report,
    collect_permissions_report,
    run_start_session,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CLI_ENV = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200"}


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _make_runner() -> Any:
    from typer.testing import CliRunner

    return CliRunner(env=_CLI_ENV)


class TestComputerCLI:
    def test_doctor_is_strictly_zero_egress(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def _forbid(*args, **kwargs):
            raise AssertionError("Network egress forbidden in computer doctor!")

        monkeypatch.setattr(socket, "create_connection", _forbid)
        monkeypatch.setattr(urllib.request, "urlopen", _forbid)

        report = collect_doctor_report(ram_gb=32.0)
        expected_keys = {
            "status",
            "os",
            "ram_gb",
            "hardware_profile",
            "permissions",
            "local_models",
            "desktop_bridge",
            "next_steps",
        }
        assert expected_keys <= set(report.keys())
        assert report["status"] == "ok"
        assert report["ram_gb"] == 32.0
        assert report["hardware_profile"]["tier"] == "balanced_32gb"
        assert report["local_models"]["zero_egress"] is True

    def test_computer_cli_module_has_zero_network_imports(self) -> None:
        source = inspect.getsource(comp_cli)
        tree = ast.parse(source)
        forbidden = {"urllib", "http", "socket", "requests", "httpx"}
        found: List[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in forbidden:
                        found.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in forbidden:
                    found.append(node.module)
        assert found == [], f"Unexpected network imports in computer.py: {found}"

    def test_permissions_report_includes_system_ui_blocklist_and_scope(self) -> None:
        report = collect_permissions_report(app_scope=["Safari"])
        assert report["app_scope"] == ["Safari"]
        assert "1password" in report["system_ui_blocklist"]
        assert "securityagent" in report["system_ui_blocklist"]
        assert report["privacy_rules"]["secret_scrubbing_enabled"] is True

    def test_start_with_mock_driver_smoke_no_os_permissions(self) -> None:
        result = run_start_session(mode="dry-run", driver="mock", apps=["Safari"])
        assert result["status"] == "ready"
        assert result["mode"] == "dry-run"
        assert result["driver"] == "mock"
        assert result["app_scope"] == ["Safari"]
        assert result["observation"]["width"] > 0
        assert result["shutdown"]["stopped"] is True

    def test_typer_cli_runner_doctor_permissions_start(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        typer = pytest.importorskip("typer")

        def _forbid(*args, **kwargs):
            raise AssertionError("Network egress forbidden in computer doctor!")

        monkeypatch.setattr(socket, "create_connection", _forbid)
        monkeypatch.setattr(urllib.request, "urlopen", _forbid)
        monkeypatch.delenv("PRAISONAI_COMPUTER_TARGET", raising=False)

        runner = _make_runner()
        resolved_app = app._resolve()
        assert isinstance(resolved_app, typer.Typer)

        r_doc = runner.invoke(resolved_app, ["doctor", "--json"])
        assert r_doc.exit_code == 0, r_doc.output
        doc_data = json.loads(r_doc.output)
        assert doc_data["status"] == "ok"
        assert "hardware_profile" in doc_data

        r_perm = runner.invoke(
            resolved_app,
            ["permissions", "--app-scope", "Safari", "--show"],
        )
        assert r_perm.exit_code == 0, r_perm.output
        assert "SYSTEM_UI blocklist" in _strip_ansi(r_perm.output)

        r_start = runner.invoke(
            resolved_app,
            ["start", "--mode", "dry-run", "--driver", "mock", "--app", "Safari", "--json"],
        )
        assert r_start.exit_code == 0, r_start.output
        start_data = json.loads(r_start.output)
        assert start_data["status"] == "ready"
        assert start_data["driver"] == "mock"

    def test_opt_in_target_desktop_delegates_without_duplicating_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: List[List[str]] = []

        def _fake_delegate(cli_args):
            captured.append(list(cli_args))
            return 0

        monkeypatch.setattr(comp_cli, "delegate_to_desktop_cli", _fake_delegate)
        runner = _make_runner()
        resolved_app = app._resolve()

        r1 = runner.invoke(resolved_app, ["doctor", "--target", "desktop", "--json"])
        assert r1.exit_code == 0, r1.output
        assert captured[-1] == ["computer", "doctor", "--json"]

        r2 = runner.invoke(resolved_app, ["permissions", "--target", "desktop", "--json"])
        assert r2.exit_code == 0, r2.output
        assert captured[-1] == ["computer", "permissions", "--json"]

        r3 = runner.invoke(
            resolved_app,
            [
                "start",
                "--target",
                "desktop",
                "--mode",
                "dry-run",
                "--goal",
                "check screen",
                "--max-steps",
                "3",
                "--json",
            ],
        )
        assert r3.exit_code == 0, r3.output
        assert captured[-1] == [
            "computer",
            "task",
            "--mode",
            "dry-run",
            "--max-steps",
            "3",
            "--json",
            "--",
            "check screen",
        ]

        r4 = runner.invoke(resolved_app, ["replay", "run-123", "--target", "desktop", "--json"])
        assert r4.exit_code == 0, r4.output
        assert captured[-1] == ["computer", "runs", "replay", "--json", "--", "run-123"]

    def test_invalid_target_exits_cleanly_code_2_no_traceback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("PRAISONAI_COMPUTER_TARGET", raising=False)
        runner = _make_runner()
        resolved_app = app._resolve()

        for argv in (
            ["doctor", "--target", "bogus"],
            ["permissions", "--target", "bogus"],
            ["start", "--target", "bogus"],
            ["replay", "run-1", "--target", "bogus"],
            ["bench", "--target", "bogus"],
        ):
            res = runner.invoke(resolved_app, argv)
            clean_out = _strip_ansi(res.output)
            assert res.exit_code == 2, f"{argv}: {clean_out}"
            assert "Traceback" not in clean_out
            assert "--target" in clean_out
            assert "bogus" in clean_out

    def test_missing_desktop_binary_exits_cleanly_code_4_text_and_json(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(comp_cli, "resolve_desktop_cli_command", lambda: None)
        runner = _make_runner()
        resolved_app = app._resolve()

        res_text = runner.invoke(resolved_app, ["doctor", "--target", "desktop"])
        clean_text = _strip_ansi(res_text.output)
        assert res_text.exit_code == 4, clean_text
        assert "Traceback" not in clean_text
        assert "PraisonAI Desktop CLI was not found" in clean_text

        res_json = runner.invoke(resolved_app, ["doctor", "--target", "desktop", "--json"])
        clean_json = _strip_ansi(res_json.output)
        assert res_json.exit_code == 4, clean_json
        assert "Traceback" not in clean_json
        payload = json.loads(clean_json)
        assert payload["ok"] is False
        assert payload["code"] == "desktop_cli_not_found"
        assert "not found" in payload["error"]

    def test_env_target_desktop_overridden_by_explicit_target_local(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: List[List[str]] = []

        def _fake_delegate(cli_args):
            captured.append(list(cli_args))
            return 0

        monkeypatch.setenv("PRAISONAI_COMPUTER_TARGET", "desktop")
        monkeypatch.setattr(comp_cli, "delegate_to_desktop_cli", _fake_delegate)

        runner = _make_runner()
        resolved_app = app._resolve()

        # Without --target, inherits PRAISONAI_COMPUTER_TARGET=desktop
        r_env = runner.invoke(resolved_app, ["doctor", "--json"])
        assert r_env.exit_code == 0, r_env.output
        assert captured == [["computer", "doctor", "--json"]]

        # Explicit --target local overrides PRAISONAI_COMPUTER_TARGET=desktop
        r_local = runner.invoke(resolved_app, ["doctor", "--target", "local", "--json"])
        assert r_local.exit_code == 0, r_local.output
        assert len(captured) == 1  # did not delegate again
        doc_data = json.loads(r_local.output)
        assert doc_data["status"] == "ok"

    def test_start_target_desktop_flags_and_option_injection_defense(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: List[List[str]] = []

        def _fake_delegate(cli_args):
            captured.append(list(cli_args))
            return 0

        monkeypatch.setattr(comp_cli, "delegate_to_desktop_cli", _fake_delegate)
        runner = _make_runner()
        resolved_app = app._resolve()

        # 1. Leading-dash --goal placed strictly after "--", omitted --max-steps not clamped to 1,
        #    --allow-drive, --local-only, --app-scope, --driver docker forwarded.
        r1 = runner.invoke(
            resolved_app,
            [
                "start",
                "--target",
                "desktop",
                "--mode",
                "drive",
                "--allow-drive",
                "--local-only",
                "--app-scope",
                "Safari",
                "--app",
                "Notes",
                "--driver",
                "docker",
                "--model",
                "ollama/qwen3-vl:8b",
                "--goal",
                "--help",
                "--json",
            ],
        )
        assert r1.exit_code == 0, r1.output
        args1 = captured[-1]
        assert "--max-steps" not in args1
        assert args1 == [
            "computer",
            "task",
            "--mode",
            "drive",
            "--model",
            "ollama/qwen3-vl:8b",
            "--target",
            "docker",
            "--scope",
            "Safari",
            "--scope",
            "Notes",
            "--local-only",
            "--allow-drive",
            "--json",
            "--",
            "--help",
        ]

        # 2. --no-local-only + --mode dry_run normalized to dry-run + --goal "--cancel"
        r2 = runner.invoke(
            resolved_app,
            [
                "start",
                "--target",
                "desktop",
                "--mode",
                "dry_run",
                "--no-local-only",
                "--driver",
                "lume",
                "--goal",
                "--cancel",
            ],
        )
        assert r2.exit_code == 0, r2.output
        assert captured[-1] == [
            "computer",
            "task",
            "--mode",
            "dry-run",
            "--target",
            "lume",
            "--no-local-only",
            "--",
            "--cancel",
        ]

        # 3. Empty --goal delegates to `computer session start`
        r3 = runner.invoke(
            resolved_app,
            [
                "start",
                "--target",
                "desktop",
                "--mode",
                "review",
                "--driver",
                "host",
                "--app-scope",
                "Finder",
                "--local-only",
                "--json",
            ],
        )
        assert r3.exit_code == 0, r3.output
        assert captured[-1] == [
            "computer",
            "session",
            "start",
            "--mode",
            "review",
            "--target",
            "host",
            "--scope",
            "Finder",
            "--local-only",
            "--json",
        ]

        # 4. --mode background cleanly rejected on desktop target (exit 2, no traceback)
        r_bad = runner.invoke(
            resolved_app,
            ["start", "--target", "desktop", "--mode", "background"],
        )
        bad_out = _strip_ansi(r_bad.output)
        assert r_bad.exit_code == 2, bad_out
        assert "Traceback" not in bad_out
        assert "background" in bad_out

    def test_desktop_ignored_flags_emit_warnings_without_failing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: List[List[str]] = []
        monkeypatch.setattr(
            comp_cli,
            "delegate_to_desktop_cli",
            lambda args: (captured.append(list(args)), 0)[1],
        )
        runner = _make_runner()
        resolved_app = app._resolve()

        # Unsupported desktop driver (--driver mock) is rejected cleanly (exit 2) instead of silently running on host
        r_mock_drv = runner.invoke(
            resolved_app,
            ["start", "--target", "desktop", "--driver", "mock"],
        )
        mock_out = _strip_ansi(r_mock_drv.output)
        assert r_mock_drv.exit_code == 2, mock_out
        assert "--driver" in mock_out
        assert "Traceback" not in mock_out

        # Blank/whitespace --app / --app-scope is rejected cleanly (exit 2) so it never clears desktop scope
        r_blank_app = runner.invoke(
            resolved_app,
            ["start", "--target", "desktop", "--app", "   "],
        )
        blank_out = _strip_ansi(r_blank_app.output)
        assert r_blank_app.exit_code == 2, blank_out
        assert "blank" in blank_out.lower()

        r_start = runner.invoke(
            resolved_app,
            [
                "start",
                "--target",
                "desktop",
                "--ollama-base-url",
                "http://127.0.0.1:11434",
                "--model",
                "qwen3-vl:8b",
            ],
        )
        start_out = _strip_ansi(r_start.output)
        assert r_start.exit_code == 0, start_out
        assert "--ollama-base-url" in start_out
        assert "--model" in start_out
        assert captured[-1] == ["computer", "session", "start", "--mode", "guide"]

        r_perm = runner.invoke(
            resolved_app,
            ["permissions", "--target", "desktop", "--app-scope", "Safari"],
        )
        perm_out = _strip_ansi(r_perm.output)
        assert r_perm.exit_code == 0, perm_out
        assert "--app-scope" in perm_out
        assert captured[-1] == ["computer", "permissions"]

        r_rep = runner.invoke(
            resolved_app,
            ["replay", "run-42", "--target", "desktop", "--root-dir", "/tmp/runs"],
        )
        rep_out = _strip_ansi(r_rep.output)
        assert r_rep.exit_code == 0, rep_out
        assert "--root-dir" in rep_out
        assert captured[-1] == ["computer", "runs", "replay", "--", "run-42"]

    def test_replay_target_desktop_puts_double_dash_before_run_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: List[List[str]] = []
        monkeypatch.setattr(
            comp_cli,
            "delegate_to_desktop_cli",
            lambda args: (captured.append(list(args)), 0)[1],
        )
        runner = _make_runner()
        resolved_app = app._resolve()

        res = runner.invoke(
            resolved_app,
            ["replay", "--target", "desktop", "--json", "--", "--help"],
        )
        assert res.exit_code == 0, res.output
        assert captured[-1] == ["computer", "runs", "replay", "--json", "--", "--help"]

    def test_bench_target_desktop_cleanly_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runner = _make_runner()
        resolved_app = app._resolve()

        # Explicit --target desktop is rejected cleanly with exit 2
        res_bad = runner.invoke(resolved_app, ["bench", "--target", "desktop"])
        bad_out = _strip_ansi(res_bad.output)
        assert res_bad.exit_code == 2, bad_out
        assert "Traceback" not in bad_out
        assert "locally only" in bad_out

        # Even if env var is set to desktop, omitting --target still runs local bench
        monkeypatch.setenv("PRAISONAI_COMPUTER_TARGET", "desktop")
        res_ok = runner.invoke(resolved_app, ["bench", "--iterations", "2", "--json"])
        assert res_ok.exit_code == 0, res_ok.output
        data = json.loads(res_ok.output)
        assert data["status"] == "ok"
        assert data["zero_egress"] is True

    def test_main_returns_int_exit_code_cleanly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        orig_delegate = comp_cli.delegate_to_desktop_cli
        monkeypatch.setattr(comp_cli, "delegate_to_desktop_cli", lambda _args: 0)
        rc_ok = comp_cli.main(["doctor", "--target", "desktop"])
        assert rc_ok == 0
        assert isinstance(rc_ok, int)

        monkeypatch.setattr(comp_cli, "delegate_to_desktop_cli", lambda _args: 7)
        rc_err = comp_cli.main(["doctor", "--target", "desktop"])
        assert rc_err == 7

        monkeypatch.setattr(comp_cli, "delegate_to_desktop_cli", orig_delegate)
        monkeypatch.setattr(comp_cli, "resolve_desktop_cli_command", lambda: None)
        rc_missing = comp_cli.main(["doctor", "--target", "desktop"])
        assert rc_missing == 4

        rc_bad = comp_cli.main(["doctor", "--target", "bogus"])
        assert rc_bad == 2

    def test_main_handles_vendored_typer_click_exceptions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        typer = pytest.importorskip("typer")
        from types import SimpleNamespace

        shown: List[str] = []

        class _VendoredExit(RuntimeError):
            def __init__(self, code: int = 0) -> None:
                super().__init__(str(code))
                self.exit_code = code

        class _VendoredClickException(Exception):
            exit_code = 2

            def show(self) -> None:
                shown.append("shown")

        fake_tclick = SimpleNamespace(
            exceptions=SimpleNamespace(
                Exit=_VendoredExit,
                ClickException=_VendoredClickException,
            )
        )
        monkeypatch.setattr(typer, "_click", fake_tclick, raising=False)

        def _raise_exit(*args: Any, **kwargs: Any) -> Any:
            raise _VendoredExit(code=5)

        monkeypatch.setattr(comp_cli, "_build_typer_app", lambda: _raise_exit)
        assert comp_cli.main(["doctor"]) == 5

        def _raise_click_exc(*args: Any, **kwargs: Any) -> Any:
            raise _VendoredClickException("bad param")

        monkeypatch.setattr(comp_cli, "_build_typer_app", lambda: _raise_click_exc)
        assert comp_cli.main(["doctor"]) == 2
        assert shown == ["shown"]


class TestDesktopCandidateValidation:
    def test_py_override_uses_sys_executable_and_expands_tilde(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_home = tmp_path / "home"
        cli_py = fake_home / "engine" / "cli.py"
        cli_py.parent.mkdir(parents=True)
        cli_py.write_text("# cli", encoding="utf-8")

        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))
        monkeypatch.setenv("PRAISONAI_DESKTOP_CLI", "~/engine/cli.py")

        resolved = comp_cli.resolve_desktop_cli_command()
        assert resolved == [sys.executable, str(cli_py)]

    def test_macos_symlink_pre_cli_parity_app_rejected_vs_capable_accepted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "darwin")

        symlink_targets: dict[str, str] = {}
        orig_realpath = os.path.realpath

        def _make_link(target: Path, link: Path) -> None:
            try:
                os.symlink(target, link)
            except (OSError, NotImplementedError):
                # Non-elevated Windows runners may disallow os.symlink; fall back to
                # a regular file plus a monkeypatched os.path.realpath resolution.
                link.write_text("#!/bin/sh\n", encoding="utf-8")
                symlink_targets[os.path.normpath(str(link))] = os.path.normpath(str(target))

        def _fake_realpath(p: Any) -> str:
            norm = os.path.normpath(str(p))
            if norm in symlink_targets:
                return orig_realpath(symlink_targets[norm])
            return orig_realpath(p)

        monkeypatch.setattr(os.path, "realpath", _fake_realpath)

        # Pre-CLI-parity .app bundle (lacks Contents/Resources/engine/cli.py)
        old_app = tmp_path / "OldPraisonAI.app"
        old_bin = old_app / "Contents" / "MacOS" / "praisonai-desktop"
        old_bin.parent.mkdir(parents=True)
        old_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        old_link = tmp_path / "homebrew_old_link"
        _make_link(old_bin, old_link)

        assert comp_cli._validate_desktop_candidate(str(old_bin)) is None
        assert comp_cli._validate_desktop_candidate(str(old_link)) is None

        # CLI-capable .app bundle (ships Contents/Resources/engine/cli.py)
        new_app = tmp_path / "PraisonAI.app"
        new_bin = new_app / "Contents" / "MacOS" / "praisonai-desktop"
        new_cli = new_app / "Contents" / "Resources" / "engine" / "cli.py"
        new_bin.parent.mkdir(parents=True)
        new_cli.parent.mkdir(parents=True)
        new_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        new_cli.write_text("# cli\n", encoding="utf-8")
        new_link = tmp_path / "homebrew_new_link"
        _make_link(new_bin, new_link)

        assert comp_cli._validate_desktop_candidate(str(new_bin)) == [str(new_bin)]
        assert comp_cli._validate_desktop_candidate(str(new_link)) == [str(new_link)]

        # resolve_desktop_cli_command skips rejected PATH symlink and resolves valid override
        monkeypatch.delenv("PRAISONAI_DESKTOP_CLI", raising=False)
        monkeypatch.setattr(shutil, "which", lambda _name: str(new_link))
        assert comp_cli.resolve_desktop_cli_command() == [str(new_link)]

    def test_windows_exe_rejected_and_cmd_prefers_python_cli_py(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.delenv("PRAISONAI_PYTHON", raising=False)
        monkeypatch.delenv("APPDATA", raising=False)

        # .exe GUI binary must be rejected
        gui_exe = tmp_path / "PraisonAI.exe"
        gui_exe.write_bytes(b"MZ")
        assert comp_cli._validate_desktop_candidate(str(gui_exe)) is None

        # .cmd without sibling engine/cli.py falls back to [cmd]
        standalone_cmd = tmp_path / "alone" / "bin" / "praisonai-desktop.cmd"
        standalone_cmd.parent.mkdir(parents=True)
        standalone_cmd.write_text("@echo off\r\n", encoding="utf-8")
        assert comp_cli._validate_desktop_candidate(str(standalone_cmd)) == [str(standalone_cmd)]

        # .cmd with sibling ..\engine\cli.py prefers direct python + cli.py
        install_root = tmp_path / "LocalApp" / "PraisonAI"
        cmd_file = install_root / "bin" / "praisonai-desktop.cmd"
        cli_py = install_root / "engine" / "cli.py"
        cmd_file.parent.mkdir(parents=True)
        cli_py.parent.mkdir(parents=True)
        cmd_file.write_text("@echo off\r\n", encoding="utf-8")
        cli_py.write_text("# cli\n", encoding="utf-8")

        # Fallback to sys.executable when neither PRAISONAI_PYTHON nor APPDATA venv exists
        assert comp_cli._validate_desktop_candidate(str(cmd_file)) == [
            sys.executable,
            os.path.realpath(str(cli_py)),
        ]

        # Prefers %APPDATA%\PraisonAI\venv\Scripts\python.exe when present
        appdata = tmp_path / "AppData"
        venv_py = appdata / "PraisonAI" / "venv" / "Scripts" / "python.exe"
        venv_py.parent.mkdir(parents=True)
        venv_py.write_bytes(b"MZ")
        monkeypatch.setenv("APPDATA", str(appdata))
        assert comp_cli._validate_desktop_candidate(str(cmd_file)) == [
            str(venv_py),
            os.path.realpath(str(cli_py)),
        ]

        # Prefers PRAISONAI_PYTHON over APPDATA venv when set
        custom_py = tmp_path / "custom_python.exe"
        custom_py.write_bytes(b"MZ")
        monkeypatch.setenv("PRAISONAI_PYTHON", str(custom_py))
        assert comp_cli._validate_desktop_candidate(str(cmd_file)) == [
            str(custom_py),
            os.path.realpath(str(cli_py)),
        ]

        # resolve_desktop_cli_command checks LOCALAPPDATA\PraisonAI\bin\praisonai-desktop.cmd
        monkeypatch.delenv("PRAISONAI_DESKTOP_CLI", raising=False)
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalApp"))
        assert comp_cli.resolve_desktop_cli_command() == [
            str(custom_py),
            os.path.realpath(str(cli_py)),
        ]

    def test_linux_usr_bin_requires_engine_cli_py(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "linux")

        # Without engine/cli.py under <prefix>/lib/PraisonAI/engine/cli.py or /usr/lib/... -> rejected
        fake_prefix = tmp_path / "usr"
        fake_bin = fake_prefix / "bin" / "praisonai-desktop"
        fake_bin.parent.mkdir(parents=True)
        fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

        orig_isfile = os.path.isfile

        def _isfile_no_sys(p: Any) -> bool:
            if str(p).replace("\\", "/") == "/usr/lib/PraisonAI/engine/cli.py":
                return False
            return orig_isfile(p)

        monkeypatch.setattr(os.path, "isfile", _isfile_no_sys)
        assert comp_cli._validate_desktop_candidate(str(fake_bin)) is None

        # With <prefix>/lib/PraisonAI/engine/cli.py -> accepted
        prefix_cli = fake_prefix / "lib" / "PraisonAI" / "engine" / "cli.py"
        prefix_cli.parent.mkdir(parents=True)
        prefix_cli.write_text("# cli\n", encoding="utf-8")
        assert comp_cli._validate_desktop_candidate(str(fake_bin)) == [str(fake_bin)]

        # Simulated /usr/bin/praisonai-desktop without vs with /usr/lib/PraisonAI/engine/cli.py
        has_usr_cli = {"val": False}

        def _fake_isfile(p: Any) -> bool:
            s = str(p).replace("\\", "/")
            if s == "/usr/bin/praisonai-desktop":
                return True
            if s == "/usr/lib/PraisonAI/engine/cli.py":
                return has_usr_cli["val"]
            return False

        monkeypatch.setattr(os.path, "isfile", _fake_isfile)
        monkeypatch.setattr(os.path, "realpath", lambda p: str(p))
        assert comp_cli._validate_desktop_candidate("/usr/bin/praisonai-desktop") is None

        has_usr_cli["val"] = True
        assert comp_cli._validate_desktop_candidate("/usr/bin/praisonai-desktop") == [
            os.path.normpath("/usr/bin/praisonai-desktop")
        ]


