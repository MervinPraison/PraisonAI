"""Unit tests for Daytona Sandbox (daytona-sdk backend)."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from praisonai_sandbox.daytona import DaytonaSandbox
from praisonaiagents.sandbox import SandboxStatus


def _daytona_sdk_module():
    mod = MagicMock()
    mod.Daytona = Mock()
    mod.DaytonaConfig = Mock()
    mod.CreateSandboxFromImageParams = Mock()
    mod.Resources = Mock()
    return mod


class TestDaytonaSandbox:
    def test_init_defaults(self):
        sandbox = DaytonaSandbox()
        assert sandbox.image == "python:3.12-slim"
        assert sandbox.sandbox_type == "daytona"
        assert not sandbox._is_running

    def test_is_available_without_key(self):
        with patch.dict(os.environ, {}, clear=True):
            sandbox = DaytonaSandbox()
            assert sandbox.is_available is False

    @patch.dict(os.environ, {"DAYTONA_API_KEY": "test-key"})
    def test_is_available_with_key_and_sdk(self):
        sandbox = DaytonaSandbox()
        with patch.dict(sys.modules, {"daytona_sdk": _daytona_sdk_module()}):
            assert sandbox.is_available is True

    @patch.dict(os.environ, {"DAYTONA_API_KEY": "test-key"})
    def test_is_available_without_sdk(self):
        sandbox = DaytonaSandbox()
        with patch.dict(sys.modules, {"daytona_sdk": None}):
            with patch(
                "builtins.__import__",
                side_effect=lambda name, *a, **k: (_ for _ in ()).throw(ImportError())
                if name == "daytona_sdk"
                else __import__(name, *a, **k),
            ):
                assert sandbox.is_available is False

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"DAYTONA_API_KEY": "test-key"})
    async def test_start_success(self):
        sandbox = DaytonaSandbox(api_key="test-key")
        mock_sandbox = Mock()
        mock_client = Mock()
        mock_client.create.return_value = mock_sandbox

        with patch.dict(sys.modules, {"daytona_sdk": _daytona_sdk_module()}):
            with patch.object(sandbox, "_get_client", return_value=mock_client):
                await sandbox.start()

        assert sandbox._is_running
        assert sandbox._sandbox is mock_sandbox
        mock_client.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_start_not_available(self):
        sandbox = DaytonaSandbox()
        with pytest.raises(RuntimeError, match="Daytona not available"):
            await sandbox.start()

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"DAYTONA_API_KEY": "test-key"})
    async def test_execute_python(self):
        sandbox = DaytonaSandbox(api_key="test-key")
        sandbox._is_running = True
        mock_response = Mock(result="daytona-ok", exit_code=0)
        mock_sandbox = Mock()
        mock_sandbox.process.exec.return_value = mock_response
        sandbox._sandbox = mock_sandbox

        result = await sandbox.execute("print('daytona-ok')", language="python")

        assert result.status == SandboxStatus.COMPLETED
        assert "daytona-ok" in (result.stdout or "")

    @pytest.mark.asyncio
    @patch.dict(os.environ, {"DAYTONA_API_KEY": "test-key"})
    async def test_stop_deletes_sandbox(self):
        sandbox = DaytonaSandbox(api_key="test-key")
        mock_sandbox = Mock()
        sandbox._sandbox = mock_sandbox
        sandbox._is_running = True

        await sandbox.stop()

        mock_sandbox.delete.assert_called_once()
        assert not sandbox._is_running

    def test_get_status(self):
        sandbox = DaytonaSandbox(api_key="secret")
        status = sandbox.get_status()
        assert status["type"] == "daytona"
        assert status["api_key_set"] is True
        assert status["running"] is False

    @pytest.mark.asyncio
    async def test_list_files_returns_all_files_beyond_100(self):
        sandbox = DaytonaSandbox(api_key="test-key")
        sandbox._is_running = True
        expected = [f"/work/f{i:03d}.txt" for i in range(120)]
        mock_sandbox = Mock()
        mock_sandbox.process.exec.return_value = Mock(
            result="\n".join(expected) + "\n",
            exit_code=0,
        )
        sandbox._sandbox = mock_sandbox

        files = await sandbox.list_files("/work")

        assert files == expected
        cmd = mock_sandbox.process.exec.call_args.args[0]
        assert "head" not in cmd
        assert "2>/dev/null" in cmd

    @pytest.mark.asyncio
    async def test_list_files_survives_unreadable_directory(self):
        sandbox = DaytonaSandbox(api_key="test-key")
        sandbox._is_running = True
        mock_sandbox = Mock()
        mock_sandbox.process.exec.return_value = Mock(
            result="/a b/x.txt\n/a b/sub/y.txt\n",
            exit_code=1,
        )
        sandbox._sandbox = mock_sandbox

        files = await sandbox.list_files("/a b")

        assert files == ["/a b/x.txt", "/a b/sub/y.txt"]
        assert mock_sandbox.process.exec.call_args.args[0] == "find '/a b' -type f 2>/dev/null"

    @pytest.mark.asyncio
    async def test_list_files_preserves_spaces_and_handles_empty_or_error(self):
        sandbox = DaytonaSandbox(api_key="test-key")
        sandbox._is_running = True
        mock_sandbox = Mock()
        sandbox._sandbox = mock_sandbox

        mock_sandbox.process.exec.return_value = Mock(
            result="/dir/trailing \n\n/dir/other.txt\n",
            exit_code=0,
        )
        assert await sandbox.list_files("/dir") == ["/dir/trailing ", "/dir/other.txt"]

        mock_sandbox.process.exec.return_value = Mock(result="", exit_code=1)
        assert await sandbox.list_files("/missing") == []

        mock_sandbox.process.exec.side_effect = RuntimeError("exec failed")
        assert await sandbox.list_files("/dir") == []

    @pytest.mark.asyncio
    async def test_list_files_does_not_split_on_non_newline_line_breaks(self):
        sandbox = DaytonaSandbox(api_key="test-key")
        sandbox._is_running = True
        expected = [
            "/dir/car\rreturn.txt",
            "/dir/line\u2028sep.txt",
            "/dir/vert\vtab.txt",
            "/dir/form\ffeed.txt",
            " /dir/leading ",
        ]
        mock_sandbox = Mock()
        mock_sandbox.process.exec.return_value = Mock(
            result="\n".join(expected) + "\n",
            exit_code=0,
        )
        sandbox._sandbox = mock_sandbox

        assert await sandbox.list_files("/dir") == expected


class _LocalDaytonaProcess:
    """Runs commands locally with merged stdout/stderr like Daytona process.exec."""

    def exec(self, command, timeout=None):
        proc = subprocess.run(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        return SimpleNamespace(result=proc.stdout, exit_code=proc.returncode)


@pytest.mark.skipif(os.name != "posix", reason="needs POSIX find")
@pytest.mark.asyncio
async def test_daytona_list_files_lists_over_100_real_files(tmp_path):
    for i in range(120):
        (tmp_path / f"f{i:03d}.txt").write_text("")
    (tmp_path / ".hidden").write_text("")

    sandbox = DaytonaSandbox(api_key="test-key")
    sandbox._is_running = True
    sandbox._sandbox = SimpleNamespace(process=_LocalDaytonaProcess())

    files = await sandbox.list_files(str(tmp_path))

    assert len(files) == 121
    assert str(tmp_path / ".hidden") in files


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0,
    reason="needs non-root POSIX permissions",
)
@pytest.mark.asyncio
async def test_daytona_list_files_survives_unreadable_subdir_without_stderr_leak(tmp_path):
    (tmp_path / "a.txt").write_text("")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o000)

    sandbox = DaytonaSandbox(api_key="test-key")
    sandbox._is_running = True
    sandbox._sandbox = SimpleNamespace(process=_LocalDaytonaProcess())

    try:
        files = await sandbox.list_files(str(tmp_path))
    finally:
        locked.chmod(0o755)

    assert sorted(files) == sorted([str(tmp_path / "a.txt"), str(tmp_path / "sub" / "b.txt")])
