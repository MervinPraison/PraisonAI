"""Doctor checks for the sandbox backends and the Docker service."""

import subprocess
import threading

import pytest

from praisonai_code.cli.features.doctor.checks import env_checks
from praisonai_code.cli.features.doctor.models import CheckStatus, DoctorConfig

BRIDGE = "praisonaiagents.sandbox._sandbox_bridge"


def _stub_types(monkeypatch, get_available_types):
    from praisonaiagents.sandbox import SandboxManager

    monkeypatch.setattr(f"{BRIDGE}.sandbox_package_available", lambda: True)
    monkeypatch.setattr(SandboxManager, "get_available_types", get_available_types)


def test_sandbox_backends_pass_counts_and_hints(monkeypatch):
    needs_host = "needs host: pass SSHSandbox(host=...) in Python"
    _stub_types(monkeypatch, lambda self: {
        "subprocess": {"available": True, "requires": []},
        "ssh": {"available": True, "requires": [needs_host]},
        "e2b": {"available": False, "requires": ["set E2B_API_KEY"]},
    })

    result = env_checks.check_sandbox_backends(DoctorConfig())

    assert result.status == CheckStatus.PASS
    assert result.message == "Sandbox backends: 2/3 available"
    assert result.metadata == {
        "available": ["ssh", "subprocess"],
        "unavailable": ["e2b"],
        "hints": {"e2b": "set E2B_API_KEY", "ssh": needs_host},
    }


def test_sandbox_backends_skip_without_package(monkeypatch):
    monkeypatch.setattr(f"{BRIDGE}.sandbox_package_available", lambda: False)

    result = env_checks.check_sandbox_backends(DoctorConfig())

    assert result.status == CheckStatus.SKIP
    assert "praisonai-sandbox not installed" in result.message


def test_sandbox_backends_never_fail(monkeypatch):
    def broken(self):
        raise RuntimeError("broken plugin")

    _stub_types(monkeypatch, broken)

    result = env_checks.check_sandbox_backends(DoctorConfig())

    assert result.status == CheckStatus.SKIP
    assert result.message == "Sandbox backends not checked: RuntimeError"


def test_sandbox_backends_that_hang_are_skipped(monkeypatch):
    release = threading.Event()
    _stub_types(monkeypatch, lambda self: release.wait(30) and {})

    try:
        result = env_checks.check_sandbox_backends(DoctorConfig(timeout=0.1))
    finally:
        release.set()

    assert result.status == CheckStatus.SKIP
    assert result.message == "Sandbox backends not checked: no answer in time"


def test_sandbox_backends_is_registered_for_the_plain_doctor():
    from praisonai_code.cli.features.doctor.registry import get_registry

    definition = get_registry().get_check("sandbox_backends")
    assert definition is not None
    assert definition.requires_deep is False


def _stub_docker(monkeypatch, run):
    monkeypatch.setattr(env_checks.shutil, "which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr(subprocess, "run", run)


def test_docker_available_asks_the_service(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        stdout = "Client:\n Version:           28.0.1\n API version:       1.48\n"
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    _stub_docker(monkeypatch, run)

    result = env_checks.check_docker_available(DoctorConfig())

    assert calls == [["docker", "version"]]
    assert result.status == CheckStatus.PASS
    assert result.message == "Docker available: 28.0.1"


@pytest.mark.parametrize("times_out", [False, True])
def test_docker_installed_but_not_answering(monkeypatch, times_out):
    def run(args, **kwargs):
        if args == ["docker", "--version"]:  # answers without the service
            return subprocess.CompletedProcess(args, 0, stdout="Docker version 28", stderr="")
        if times_out:
            raise subprocess.TimeoutExpired(args, 5)
        return subprocess.CompletedProcess(args, 1, stdout="", stderr="no daemon")

    _stub_docker(monkeypatch, run)

    result = env_checks.check_docker_available(DoctorConfig())

    assert result.status == CheckStatus.WARN
    assert result.message == "Docker found but not responding"


def test_docker_check_gives_up_before_the_engine_does(monkeypatch):
    waits = []

    def run(args, **kwargs):
        waits.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    _stub_docker(monkeypatch, run)

    for timeout in (10.0, 5.0, 3.0):
        env_checks.check_docker_available(DoctorConfig(timeout=timeout))

    assert waits == [5, 4.0, pytest.approx(2.4)]
