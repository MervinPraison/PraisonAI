"""Unit tests for Novita Sandbox (novita-sandbox backend)."""

from __future__ import annotations

import os
import sys
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from praisonai_sandbox.novita import NovitaSandbox
from praisonaiagents.sandbox import ResourceLimits, SandboxStatus


def _novita_sdk_module():
    mod = MagicMock()
    mod.core = MagicMock()
    mod.core.AsyncSandbox = MagicMock()
    return mod


class TestNovitaSandbox:
    def test_init_defaults(self):
        sandbox = NovitaSandbox()
        assert sandbox.sandbox_type == "novita"
        assert not sandbox._is_running

    def test_is_available_without_key(self):
        with patch.dict(os.environ, {}, clear=True):
            sandbox = NovitaSandbox()
            assert sandbox.is_available is False

    @patch.dict(os.environ, {"NOVITA_API_KEY": "test-key"})
    def test_is_available_with_key_and_sdk(self):
        sandbox = NovitaSandbox()
        with patch.dict(sys.modules, {"novita_sandbox": _novita_sdk_module()}):
            assert sandbox.is_available is True

    @patch.dict(os.environ, {"NOVITA_API_KEY": "test-key"})
    @patch("importlib.import_module", side_effect=ImportError())
    def test_is_available_without_sdk(self, mock_import):
        sandbox = NovitaSandbox()
        assert sandbox.is_available is False

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"NOVITA_API_KEY": "test-key"})
    async def test_start_success(self):
        sandbox = NovitaSandbox()
        mock_sandbox = AsyncMock()
        mock_async_sandbox_cls = AsyncMock()
        mock_async_sandbox_cls.create = AsyncMock(return_value=mock_sandbox)

        with patch("praisonai_sandbox.novita.NovitaSandbox.is_available", True):
            with patch.dict(
                sys.modules,
                {"novita_sandbox.core": MagicMock(AsyncSandbox=mock_async_sandbox_cls)},
            ):
                await sandbox.start()

        assert sandbox._is_running
        assert sandbox._sandbox is mock_sandbox
        mock_async_sandbox_cls.create.assert_called_once_with(timeout=300)

    @pytest.mark.asyncio
    async def test_start_not_available(self):
        sandbox = NovitaSandbox()
        with patch("praisonai_sandbox.novita.NovitaSandbox.is_available", False):
            with pytest.raises(RuntimeError, match="Novita is not available"):
                await sandbox.start()

    @pytest.mark.asyncio
    async def test_execute_python(self):
        sandbox = NovitaSandbox()
        sandbox._is_running = True
        mock_result = Mock(stdout="novita-ok", stderr="", exit_code=0, error=None)
        mock_sandbox = AsyncMock()
        mock_sandbox.commands.run = AsyncMock(return_value=mock_result)
        sandbox._sandbox = mock_sandbox

        result = await sandbox.execute("print('novita-ok')", language="python")

        assert result.status == SandboxStatus.COMPLETED
        assert "novita-ok" in (result.stdout or "")

    @pytest.mark.asyncio
    async def test_stop_kills_sandbox(self):
        sandbox = NovitaSandbox()
        mock_sandbox = AsyncMock()
        sandbox._sandbox = mock_sandbox
        sandbox._is_running = True

        await sandbox.stop()

        mock_sandbox.kill.assert_called_once()
        assert not sandbox._is_running

    def test_get_status(self):
        with patch.dict(os.environ, {"NOVITA_API_KEY": "secret"}):
            sandbox = NovitaSandbox()
            status = sandbox.get_status()
        assert status["type"] == "novita"
        assert status["api_key_set"] is True
        assert status["running"] is False


class _ExitError(Exception):
    """Same shape as novita_sandbox's CommandExitException."""

    def __init__(self, exit_code, stdout="", stderr=""):
        super().__init__(f"Command exited with code {exit_code} and error:\n{stderr}")
        self.exit_code, self.stdout, self.stderr = exit_code, stdout, stderr


@pytest.fixture
def running():
    sandbox = NovitaSandbox()
    sandbox._is_running = True
    sandbox._sandbox = AsyncMock()
    return sandbox


@pytest.mark.asyncio
async def test_failing_command_keeps_exit_code_and_output(running):
    # The word "timeout" in the output must not turn this into a time limit.
    running._sandbox.commands.run.side_effect = _ExitError(3, "2 failed\n", "connect timeout\n")

    result = await running.run_command("pytest")

    assert (result.status, result.exit_code) == (SandboxStatus.FAILED, 3)
    assert (result.stdout, result.stderr) == ("2 failed\n", "connect timeout\n")
    assert "code 3" in result.error  # what an agent is shown


@pytest.mark.asyncio
async def test_a_real_time_limit_is_still_a_timeout(running):
    running._sandbox.commands.run.side_effect = Exception("likely due to exceeding 'timeout'")
    assert (await running.run_command("sleep 100")).status == SandboxStatus.TIMEOUT


@pytest.mark.asyncio
@pytest.mark.parametrize("limit, lifetime", [(60, 300), (900, 960)])
async def test_every_command_starts_the_lifetime_again(running, limit, lifetime):
    ok = Mock(stdout="ok", stderr="", exit_code=0, error=None)
    running._sandbox.commands.run.return_value = ok
    limits = ResourceLimits(timeout_seconds=limit)

    await running.run_command("true", limits=limits)
    running._sandbox.set_timeout.assert_awaited_once_with(lifetime)

    running._sandbox.set_timeout.side_effect = Exception("API not reachable")
    result = await running.run_command("true", limits=limits)
    assert result.status == SandboxStatus.COMPLETED


@pytest.mark.asyncio
async def test_binary_files(running):
    data = b"\x89PNG\xff\x00"
    running._sandbox.files.read.return_value = bytearray(data)

    assert await running.write_file("/a.png", data) is True
    running._sandbox.files.write.assert_awaited_once_with("/a.png", data)
    assert await running.read_file("/a.png") == data

    running._sandbox.files.read.return_value = bytearray(b"text")
    assert await running.read_file("/a.txt") == "text"
    running._sandbox.files.read.assert_awaited_with("/a.txt", format="bytes")
