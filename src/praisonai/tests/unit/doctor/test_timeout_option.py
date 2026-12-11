"""Regression tests: ``praisonai doctor --timeout`` is a real, honoured option (#7463)."""
from unittest.mock import patch

from typer.testing import CliRunner

from praisonai.cli.commands import doctor as doctor_cmd
from praisonai.cli.features.doctor.engine import DoctorEngine
from praisonai.cli.features.doctor.handler import DoctorHandler
from praisonai.cli.features.doctor.models import (
    CheckCategory,
    CheckResult,
    CheckStatus,
    DoctorConfig,
)


def test_typer_doctor_accepts_timeout_and_forwards_it():
    runner = CliRunner()
    with patch.object(doctor_cmd, "_run_doctor", return_value=0) as run:
        result = runner.invoke(doctor_cmd.app, ["--timeout", "60"])
    assert result.exit_code == 0, result.output
    args = run.call_args[0][0]
    assert args[args.index("--timeout") + 1] == "60.0"


def test_typer_doctor_without_timeout_keeps_default_args():
    runner = CliRunner()
    with patch.object(doctor_cmd, "_run_doctor", return_value=0) as run:
        result = runner.invoke(doctor_cmd.app, [])
    assert result.exit_code == 0, result.output
    assert "--timeout" not in run.call_args[0][0]


def test_handler_honours_timeout_above_ten_seconds_without_deep():
    handler = DoctorHandler()
    config = handler._build_config(handler._parse_args(["--timeout", "60"]))
    assert config.timeout == 60.0


def test_handler_default_timeout_unchanged():
    handler = DoctorHandler()
    config = handler._build_config(handler._parse_args([]))
    assert config.timeout == 10.0


def test_timeout_remediation_cites_real_option():
    from threading import Event

    def slow_check(config):
        Event().wait(0.25)
        return CheckResult(
            id="slow",
            title="Slow",
            category=CheckCategory.ENVIRONMENT,
            status=CheckStatus.PASS,
            message="OK",
        )

    engine = DoctorEngine(DoctorConfig(timeout=0.05))
    result = engine.run_check("slow", slow_check, timeout=0.05)
    assert result.status == CheckStatus.ERROR
    assert "praisonai doctor --timeout" in result.remediation
