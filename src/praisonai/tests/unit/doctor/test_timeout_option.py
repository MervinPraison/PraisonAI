"""Regression tests: ``praisonai doctor --timeout`` is a real, honoured option (#7463)."""
from threading import Event

import pytest
from typer import BadParameter
from typer.testing import CliRunner

from praisonai.cli.commands import doctor as doctor_cmd
from praisonai_code.cli.features.doctor.engine import DoctorEngine
from praisonai_code.cli.features.doctor.handler import DoctorHandler
from praisonai_code.cli.features.doctor.models import (
    CheckCategory,
    CheckResult,
    CheckStatus,
    DoctorConfig,
    DoctorReport,
)


@pytest.mark.parametrize(
    ("flags", "timeout"),
    [([], 10.0), (["--timeout", "60"], 60.0), (["--quick", "--timeout", "25"], 25.0)],
)
def test_doctor_applies_timeout_to_engine(monkeypatch, flags, timeout):
    seen = []

    def run(engine, categories):
        seen.append(engine.config.timeout)
        return DoctorReport()

    monkeypatch.setattr(DoctorHandler, "_register_checks", lambda self: None)
    monkeypatch.setattr(DoctorEngine, "run", run)

    result = CliRunner().invoke(doctor_cmd.app, flags)

    assert result.exit_code == 0, result.output
    assert seen == [timeout]


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--timeout", "0"], "must be a positive finite number"),
        (["--timeout", "-1"], "must be a positive finite number"),
        (["--timeout", "inf"], "must be a positive finite number"),
        (["--timeout", "nan"], "must be a positive finite number"),
        (["--timeout", "60", "env"], "use with the full report or --quick"),
    ],
)
def test_doctor_rejects_invalid_timeout(flags, message):
    result = CliRunner().invoke(doctor_cmd.app, flags, standalone_mode=False)

    assert isinstance(result.exception, BadParameter)
    assert result.exception.exit_code == 2
    assert str(result.exception) == message


def test_timeout_remediation_cites_real_option():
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
