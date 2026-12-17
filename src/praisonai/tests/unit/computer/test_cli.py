"""Deterministic unit tests for praisonai.computer.cli."""

from __future__ import annotations

import json
import socket
import urllib.request
import pytest

from praisonai.cli.commands.computer import (
    app,
    collect_doctor_report,
    collect_permissions_report,
    run_start_session,
)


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
        from typer.testing import CliRunner

        def _forbid(*args, **kwargs):
            raise AssertionError("Network egress forbidden in computer doctor!")

        monkeypatch.setattr(socket, "create_connection", _forbid)
        monkeypatch.setattr(urllib.request, "urlopen", _forbid)

        runner = CliRunner()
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
        assert "SYSTEM_UI blocklist" in r_perm.output

        r_start = runner.invoke(
            resolved_app,
            ["start", "--mode", "dry-run", "--driver", "mock", "--app", "Safari", "--json"],
        )
        assert r_start.exit_code == 0, r_start.output
        start_data = json.loads(r_start.output)
        assert start_data["status"] == "ready"
        assert start_data["driver"] == "mock"
