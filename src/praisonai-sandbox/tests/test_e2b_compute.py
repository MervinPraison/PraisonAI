"""E2B compute: failing commands, binary downloads and the lifetime of the sandbox."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from praisonai_sandbox.compute.e2b import E2BCompute


class ExitError(Exception):
    """Same shape as e2b.CommandExitException."""

    def __init__(self, exit_code, stdout="", stderr=""):
        super().__init__(f"Command exited with code {exit_code} and error:\n{stderr}")
        self.exit_code, self.stdout, self.stderr = exit_code, stdout, stderr


@pytest.fixture
def sandbox():
    return Mock()


@pytest.fixture
def compute(sandbox):
    provider = E2BCompute(api_key="x")
    provider._sandboxes["i"] = {
        "sandbox": sandbox, "config": SimpleNamespace(idle_timeout_s=300)}
    return provider


def test_a_failing_command_keeps_exit_code_and_output(compute, sandbox):
    sandbox.commands.run.side_effect = ExitError(1, "2 failed\n", "a warning\n")
    assert compute._execute_sync("i", "pytest", 30) == {
        "stdout": "2 failed\n", "stderr": "a warning\n", "exit_code": 1}


def test_a_broken_connection_is_still_minus_one(compute, sandbox):
    sandbox.commands.run.side_effect = RuntimeError("connection lost")
    assert compute._execute_sync("i", "true", 30) == {
        "stdout": "", "stderr": "connection lost", "exit_code": -1}


@pytest.mark.parametrize("timeout, lifetime", [(30, 300), (900, 960), (None, 300)])
def test_every_command_starts_the_lifetime_again(compute, sandbox, timeout, lifetime):
    sandbox.commands.run.return_value = Mock(stdout="ok", stderr="", exit_code=0)

    compute._execute_sync("i", "true", timeout)
    sandbox.set_timeout.assert_called_once_with(lifetime)

    sandbox.set_timeout.side_effect = RuntimeError("API not reachable")
    assert compute._execute_sync("i", "true", timeout)["stdout"] == "ok"


def test_a_binary_file_is_downloaded_unchanged(compute, sandbox, tmp_path):
    data = b"\x89PNG\r\n\xff\x00"
    sandbox.files.read.return_value = bytearray(data)
    target = tmp_path / "a.png"

    assert compute._download_sync("i", "/a.png", str(target)) is True
    assert target.read_bytes() == data
    sandbox.files.read.assert_called_once_with("/a.png", format="bytes")
