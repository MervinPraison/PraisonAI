"""
Unit tests for Modal Sandbox implementation.
"""

import contextlib
import os
import pytest
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from praisonai_sandbox.modal import ModalSandbox
from praisonaiagents.sandbox import SandboxStatus, ResourceLimits


class TestModalSandbox:
    """Test Modal sandbox implementation."""
    
    def test_init(self):
        """Test Modal sandbox initialization."""
        sandbox = ModalSandbox(
            gpu="A100",
            image="python:3.11",
            timeout=300
        )
        
        assert sandbox.gpu == "A100"
        assert sandbox.image == "python:3.11"
        assert sandbox.timeout == 300
        assert sandbox.sandbox_type == "modal"
        assert not sandbox._is_running
    
    def test_is_available_without_modal(self):
        """Test availability check when modal is not available."""
        real_import = __import__

        def _import(name, *args, **kwargs):
            if name == "modal" or name.startswith("modal."):
                raise ImportError("modal not installed")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_import):
            sandbox = ModalSandbox()
            assert not sandbox.is_available
    
    def test_is_available_with_modal(self):
        """Test availability check when modal is available."""
        with patch.dict(sys.modules, {"modal": MagicMock()}):
            sandbox = ModalSandbox()
            assert sandbox.is_available
    
    @pytest.mark.asyncio
    async def test_start_without_modal(self):
        """Test start fails without modal."""
        with patch.object(ModalSandbox, 'is_available', False):
            sandbox = ModalSandbox()
            
            with pytest.raises(RuntimeError, match="Modal backend not available"):
                await sandbox.start()
    
    @pytest.mark.asyncio
    async def test_start_with_mocked_modal(self):
        """Test successful start with mocked modal."""
        mock_modal = MagicMock()
        mock_app = MagicMock()
        mock_modal.App.return_value = mock_app
        mock_app.function.return_value = lambda *args, **kwargs: (lambda fn: fn)
        mock_modal.Image.from_registry.return_value.pip_install.return_value = MagicMock()
        
        with patch.dict(sys.modules, {"modal": mock_modal}):
            
            sandbox = ModalSandbox(gpu="A100")
            
            await sandbox.start()
            
            assert sandbox._is_running
            assert sandbox._app == mock_app
            mock_modal.App.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_stop(self):
        """Test stopping Modal app."""
        sandbox = ModalSandbox()
        sandbox._app = MagicMock()
        sandbox._function = MagicMock()
        sandbox._is_running = True
        
        await sandbox.stop()
        
        assert not sandbox._is_running
        assert sandbox._app is None
        assert sandbox._function is None
    
    @pytest.mark.asyncio
    async def test_execute_python_code(self):
        """Test executing Python code on Modal."""
        mock_function = AsyncMock()
        mock_function.remote.aio.return_value = {
            "exit_code": 0,
            "stdout": "Hello, World!",
            "stderr": ""
        }
        
        with patch.object(ModalSandbox, 'is_available', True):
            sandbox = ModalSandbox()
            sandbox._function = mock_function
            sandbox._is_running = True
            
            result = await sandbox.execute("print('Hello, World!')", "python")
            
            assert result.status == SandboxStatus.COMPLETED
            assert result.exit_code == 0
            assert result.stdout == "Hello, World!"
            assert result.stderr == ""
            assert result.success
            mock_function.remote.aio.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_execute_with_error(self):
        """Test executing code that fails on Modal."""
        mock_function = AsyncMock()
        mock_function.remote.aio.return_value = {
            "exit_code": 1,
            "stdout": "",
            "stderr": "SyntaxError: invalid syntax"
        }
        
        with patch.object(ModalSandbox, 'is_available', True):
            sandbox = ModalSandbox()
            sandbox._function = mock_function
            sandbox._is_running = True
            
            result = await sandbox.execute("invalid python code", "python")
            
            assert result.status == SandboxStatus.FAILED
            assert result.exit_code == 1
            assert not result.success
    
    @pytest.mark.asyncio
    async def test_execute_timeout(self):
        """Test execution timeout on Modal."""
        mock_function = AsyncMock()
        mock_function.remote.aio.side_effect = Exception("Timeout error")
        
        with patch.object(ModalSandbox, 'is_available', True):
            sandbox = ModalSandbox()
            sandbox._function = mock_function
            sandbox._is_running = True
            
            result = await sandbox.execute("import time; time.sleep(1000)", "python")
            
            assert result.status == SandboxStatus.TIMEOUT
            assert result.error == "Timeout error"
    
    @pytest.mark.asyncio
    async def test_execute_bash_code(self):
        """Test executing bash code on Modal."""
        mock_function = AsyncMock()
        mock_function.remote.aio.return_value = {
            "exit_code": 0,
            "stdout": "total 4",
            "stderr": ""
        }
        
        with patch.object(ModalSandbox, 'is_available', True):
            sandbox = ModalSandbox()
            sandbox._function = mock_function
            sandbox._is_running = True
            
            result = await sandbox.execute("ls -la", "bash")
            
            assert result.status == SandboxStatus.COMPLETED
            assert result.exit_code == 0
            assert result.stdout == "total 4"
    
    @pytest.mark.asyncio
    async def test_run_command(self):
        """Test running shell command on Modal."""
        mock_function = AsyncMock()
        mock_function.remote.aio.return_value = {
            "exit_code": 0,
            "stdout": "Hello from bash",
            "stderr": ""
        }
        
        sandbox = ModalSandbox()
        sandbox._function = mock_function
        sandbox._is_running = True
        
        result = await sandbox.run_command("echo 'Hello from bash'")
        
        assert result.status == SandboxStatus.COMPLETED
        assert result.exit_code == 0
        assert result.stdout == "Hello from bash"
    
    @pytest.mark.asyncio
    async def test_execute_file_not_found(self):
        """Test executing file that doesn't exist."""
        with patch.object(ModalSandbox, 'read_file', return_value=None):
            sandbox = ModalSandbox()
            
            result = await sandbox.execute_file("/nonexistent/file.py")
            
            assert result.status == SandboxStatus.FAILED
            # "File not found" sent the user hunting for a path problem. The
            # real cause is that this backend cannot store files at all.
            assert "no file storage" in result.error
    
    @pytest.mark.asyncio
    async def test_write_file_warning(self):
        """Test write file shows warning for stateless functions."""
        sandbox = ModalSandbox()
        
        with patch('praisonai_sandbox.modal.logger.warning') as mock_warning:
            result = await sandbox.write_file("/tmp/test.py", "print('Hello')")
            
            # This asserted `result` -- pinning a True return from a call that
            # wrote nothing. Modal has no file storage here, so False is the
            # honest answer and callers that check the return value already
            # branch on it.
            assert result is False
            mock_warning.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_read_file_warning(self):
        """Test read file shows warning for stateless functions."""
        sandbox = ModalSandbox()
        
        with patch('praisonai_sandbox.modal.logger.warning') as mock_warning:
            result = await sandbox.read_file("/tmp/test.py")
            
            assert result is None
            mock_warning.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_list_files_warning(self):
        """Test list files shows warning for stateless functions."""
        sandbox = ModalSandbox()
        
        with patch('praisonai_sandbox.modal.logger.warning') as mock_warning:
            result = await sandbox.list_files("/")
            
            assert result == []
            mock_warning.assert_called_once()
    
    def test_get_status(self):
        """Test getting sandbox status."""
        sandbox = ModalSandbox(
            gpu="A100",
            image="python:3.11",
            timeout=300
        )
        
        status = sandbox.get_status()
        
        assert status["type"] == "modal"
        assert status["gpu"] == "A100"
        assert status["image"] == "python:3.11"
        assert status["timeout"] == 300
        assert not status["running"]
    
    @pytest.mark.asyncio
    async def test_cleanup(self):
        """Test cleanup operation."""
        sandbox = ModalSandbox()
        
        with patch('praisonai_sandbox.modal.logger.info') as mock_info:
            await sandbox.cleanup()
            mock_info.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_reset(self):
        """Test reset operation."""
        sandbox = ModalSandbox()
        
        with patch('praisonai_sandbox.modal.logger.info') as mock_info:
            await sandbox.reset()
            mock_info.assert_called_once()
    
    def test_init_with_defaults(self):
        """Test initialization with default values."""
        sandbox = ModalSandbox()
        
        assert sandbox.gpu is None
        # The default image follows the RUNNING interpreter, not a hardcoded
        # 3.11. A serialized Modal function is pickled locally and unpickled in
        # the image, so a mismatch fails with "defined with Python 3.12, but
        # its Image has 3.11" -- which is what a fixed 3.11 default caused for
        # everyone not on 3.11.
        import sys

        assert sandbox.image == f"python:{sys.version_info.major}.{sys.version_info.minor}"
        assert sandbox.timeout == 300
        assert sandbox.app_name.startswith("praisonai-sandbox-")
    
    def test_init_with_custom_app_name(self):
        """Test initialization with custom app name."""
        custom_name = "my-custom-app"
        sandbox = ModalSandbox(app_name=custom_name)
        
        assert sandbox.app_name == custom_name


async def _started(**kwargs):
    """A started sandbox whose remote function runs here. Returns it with the
    arguments that the function was registered with."""
    registered = {}

    def function(**options):
        registered.update(options)
        return lambda fn: fn

    app = MagicMock()
    app.function = function
    app.run.return_value.__aenter__ = AsyncMock()
    # spec: the current package has no modal.gpu
    modal = MagicMock(spec=["App", "Image"])
    modal.App.return_value = app
    with patch.dict(sys.modules, {"modal": modal}):
        sandbox = ModalSandbox(**kwargs)
        await sandbox.start()
    execute_code = sandbox._function

    async def aio(**arguments):
        return execute_code(**arguments)

    sandbox._function = SimpleNamespace(remote=SimpleNamespace(aio=aio))
    return sandbox, registered


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu", ["A100", "a10g", "H100:2", "no-such-card", None])
async def test_the_gpu_name_goes_to_modal_as_it_is(gpu):
    _, registered = await _started(gpu=gpu)
    assert registered["gpu"] == gpu


@pytest.mark.asyncio
async def test_a_list_keeps_its_items_apart():
    sandbox, _ = await _started()
    code = "import sys; print(sys.argv[1:])"
    result = await sandbox.run_command([sys.executable, "-c", code, "a b", "$HOME;id"])
    assert result.stdout == "['a b', '$HOME;id']\n"


@pytest.mark.asyncio
async def test_working_dir_is_used(tmp_path):
    sandbox, _ = await _started()
    result = await sandbox.run_command("pwd -P", working_dir=str(tmp_path))
    assert result.stdout.strip() == str(tmp_path.resolve())
    result = await sandbox.run_command("true", working_dir=str(tmp_path / "missing"))
    assert result.status == SandboxStatus.FAILED


@pytest.mark.asyncio
async def test_a_run_over_its_limit_is_a_timeout():
    sandbox, _ = await _started()
    result = await sandbox.run_command(
        "echo started; exec sleep 20", limits=ResourceLimits(timeout_seconds=1))
    assert (result.status, result.exit_code) == (SandboxStatus.TIMEOUT, 124)
    assert result.stdout == "started\n"
    assert result.error == "Execution timed out after 1s"


@pytest.mark.asyncio
async def test_exit_code_124_of_a_script_is_not_a_timeout():
    sandbox, _ = await _started()
    result = await sandbox.run_command("exit 124")
    assert (result.status, result.exit_code) == (SandboxStatus.FAILED, 124)
    assert result.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("limits, expected", [
    (None, 100), (ResourceLimits(timeout_seconds=7), 7), (ResourceLimits(timeout_seconds=900), 100)])
async def test_the_smaller_limit_counts(limits, expected):
    sandbox, _ = await _started(timeout=100)
    fake_proc = MagicMock()
    fake_proc.returncode = 0
    fake_proc.communicate.return_value = ("", "")
    with patch("subprocess.Popen", return_value=fake_proc):
        await sandbox.execute("pass", limits=limits)
    assert fake_proc.communicate.call_args.kwargs["timeout"] == expected


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # On Linux a reparented grandchild can linger briefly as a zombie ('Z')
    # until PID 1 reaps it; a zombie is already dead.
    stat_path = f"/proc/{pid}/stat"
    if os.path.exists(stat_path):
        try:
            with open(stat_path, encoding="utf-8", errors="replace") as f:
                stat = f.read()
            parts = stat.rsplit(")", 1)
            if len(parts) == 2 and parts[1].split()[0] == "Z":
                return False
        except OSError:
            return False
    return True


def _wait_pid_dead(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while _is_pid_alive(pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


@pytest.mark.skipif(os.name != "posix", reason="needs POSIX process groups")
@pytest.mark.asyncio
async def test_timeout_kills_grandchild_processes(tmp_path):
    sandbox, _ = await _started()
    pid_file = tmp_path / "grandchild.pid"
    script = (
        f"sleep 30 >/dev/null 2>&1 &\n"
        f"echo $! > {pid_file}\n"
        "echo started\n"
        "wait\n"
    )
    result = await sandbox.run_command(
        script, limits=ResourceLimits(timeout_seconds=1)
    )
    assert (result.status, result.exit_code) == (SandboxStatus.TIMEOUT, 124)
    assert result.stdout == "started\n"
    assert result.error == "Execution timed out after 1s"

    grandchild_pid = int(pid_file.read_text().strip())
    try:
        assert _wait_pid_dead(grandchild_pid), f"grandchild {grandchild_pid} still alive"
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(grandchild_pid, signal.SIGKILL)


@pytest.mark.skipif(os.name != "posix", reason="needs POSIX process groups")
@pytest.mark.asyncio
async def test_timeout_sigkills_sigterm_ignoring_closed_pipe_grandchild(tmp_path):
    sandbox, _ = await _started()
    pid_file = tmp_path / "stubborn_grandchild.pid"
    script = (
        f"(trap '' TERM; exec sleep 30) >/dev/null 2>&1 &\n"
        f"echo $! > {pid_file}\n"
        "echo started\n"
        "wait\n"
    )
    result = await sandbox.run_command(
        script, limits=ResourceLimits(timeout_seconds=1)
    )
    assert (result.status, result.exit_code) == (SandboxStatus.TIMEOUT, 124)
    assert result.stdout == "started\n"
    assert result.error == "Execution timed out after 1s"

    grandchild_pid = int(pid_file.read_text().strip())
    try:
        assert _wait_pid_dead(grandchild_pid), (
            f"SIGTERM-ignoring closed-pipe grandchild {grandchild_pid} escaped SIGKILL"
        )
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(grandchild_pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_timeout_escalates_sigterm_to_sigkill_on_process_group():
    sandbox, _ = await _started(timeout=10)
    fake_proc = MagicMock()
    fake_proc.pid = 424242
    fake_proc.returncode = -9
    fake_proc.communicate.side_effect = [
        subprocess.TimeoutExpired(["bash", "x.sh"], 1, output=b"partial\n", stderr=b"err\n"),
        subprocess.TimeoutExpired(["bash", "x.sh"], 2, output=b"partial\n", stderr=b"err\n"),
        ("partial\n", "err\n"),
    ]

    sent_signals = []

    def fake_killpg(pid, sig):
        if sig == 0:
            raise ProcessLookupError
        sent_signals.append((pid, sig))

    with patch("subprocess.Popen", return_value=fake_proc) as popen, \
         patch("os.name", "posix"), \
         patch("os.killpg", side_effect=fake_killpg, create=True):
        result = await sandbox.execute("pass", limits=ResourceLimits(timeout_seconds=1))

    assert popen.call_args.kwargs["start_new_session"] is True
    assert sent_signals == [
        (424242, signal.SIGTERM),
        (424242, signal.SIGKILL),
    ]
    assert (result.status, result.exit_code) == (SandboxStatus.TIMEOUT, 124)
    assert result.stdout == "partial\n"
    assert result.stderr == "err\n"
    assert result.error == "Execution timed out after 1s"


@pytest.mark.asyncio
async def test_windows_timeout_bounds_communicate_and_closes_pipes():
    sandbox, _ = await _started(timeout=10)
    fake_proc = MagicMock()
    fake_proc.pid = 12345
    fake_proc.stdout = MagicMock()
    fake_proc.stderr = MagicMock()
    fake_proc.communicate.side_effect = [
        subprocess.TimeoutExpired(["python", "x.py"], 1, output=b"win\n", stderr=b""),
        subprocess.TimeoutExpired(["python", "x.py"], 1, output=b"win\n", stderr=b""),
    ]

    with patch("subprocess.Popen", return_value=fake_proc) as popen, \
         patch("os.name", "nt"):
        result = await sandbox.execute("pass", limits=ResourceLimits(timeout_seconds=1))

    assert popen.call_args.kwargs["start_new_session"] is False
    fake_proc.kill.assert_called_once()
    assert fake_proc.communicate.call_args_list[-1].kwargs == {"timeout": 1}
    fake_proc.stdout.close.assert_called_once()
    fake_proc.stderr.close.assert_called_once()
    fake_proc.poll.assert_called_once()
    assert (result.status, result.exit_code) == (SandboxStatus.TIMEOUT, 124)
    assert result.stdout == "win\n"
    assert result.error == "Execution timed out after 1s"


@pytest.mark.skipif(os.name != "posix", reason="needs POSIX process groups")
@pytest.mark.asyncio
async def test_timeout_invalid_utf8_preserves_output_and_sigkills_grandchild(tmp_path):
    sandbox, _ = await _started()
    pid_file = tmp_path / "utf8_grandchild.pid"
    grandchild_code = (
        "import os, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
        "time.sleep(30)"
    )
    code = (
        "import os, subprocess, sys, time\n"
        "child = subprocess.Popen(\n"
        f"    [sys.executable, '-c', {grandchild_code!r}],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        f"while not os.path.exists({str(pid_file)!r}) or not open({str(pid_file)!r}).read().strip():\n"
        "    time.sleep(0.01)\n"
        "sys.stdout.buffer.write(b'hi\\xff')\n"
        "sys.stdout.buffer.flush()\n"
        "time.sleep(30)\n"
    )
    try:
        result = await sandbox.execute(
            code, "python", limits=ResourceLimits(timeout_seconds=1)
        )
        assert (result.status, result.exit_code) == (SandboxStatus.TIMEOUT, 124)
        assert result.stdout == "hi\ufffd"
        assert result.error == "Execution timed out after 1s"

        grandchild_pid = int(pid_file.read_text().strip())
        assert _wait_pid_dead(grandchild_pid), (
            f"SIGTERM-ignoring closed-pipe grandchild {grandchild_pid} escaped SIGKILL"
        )
    finally:
        if pid_file.exists():
            raw_pid = pid_file.read_text().strip()
            if raw_pid:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(raw_pid), signal.SIGKILL)


@pytest.mark.asyncio
async def test_keyboard_interrupt_kills_process_group_and_closes_pipes():
    sandbox, _ = await _started(timeout=10)
    fake_proc = MagicMock()
    fake_proc.pid = 515151
    fake_proc.stdout = MagicMock()
    fake_proc.stderr = MagicMock()
    fake_proc.communicate.side_effect = KeyboardInterrupt()

    sent_signals = []

    def fake_killpg(pid, sig):
        sent_signals.append((pid, sig))

    with patch("subprocess.Popen", return_value=fake_proc) as popen, \
         patch("os.name", "posix"), \
         patch("os.killpg", side_effect=fake_killpg, create=True):
        with pytest.raises(KeyboardInterrupt):
            await sandbox.execute("pass", limits=ResourceLimits(timeout_seconds=1))

    assert popen.call_args.kwargs["encoding"] == "utf-8"
    assert popen.call_args.kwargs["errors"] == "replace"
    assert sent_signals == [(515151, signal.SIGKILL)]
    fake_proc.stdout.close.assert_called_once()
    fake_proc.stderr.close.assert_called_once()
    fake_proc.poll.assert_called_once()


@pytest.mark.asyncio
async def test_windows_keyboard_interrupt_kills_process_and_closes_pipes():
    sandbox, _ = await _started(timeout=10)
    fake_proc = MagicMock()
    fake_proc.pid = 616161
    fake_proc.stdout = MagicMock()
    fake_proc.stderr = MagicMock()
    fake_proc.communicate.side_effect = KeyboardInterrupt()

    with patch("subprocess.Popen", return_value=fake_proc), \
         patch("os.name", "nt"):
        with pytest.raises(KeyboardInterrupt):
            await sandbox.execute("pass", limits=ResourceLimits(timeout_seconds=1))

    fake_proc.kill.assert_called_once()
    fake_proc.stdout.close.assert_called_once()
    fake_proc.stderr.close.assert_called_once()
    fake_proc.poll.assert_called_once()
