"""
Unit tests for SSH Sandbox implementation.
"""

import asyncio
import os
import pytest
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from praisonai_sandbox.ssh import SSHSandbox, _CommandTimeoutError
from praisonaiagents.sandbox import SandboxStatus, ResourceLimits


class TestSSHSandbox:
    """Test SSH sandbox implementation."""
    
    def test_init(self):
        """Test SSH sandbox initialization."""
        sandbox = SSHSandbox(
            host="test.example.com",
            user="testuser",
            key_file="~/.ssh/id_rsa"
        )
        
        assert sandbox.host == "test.example.com"
        assert sandbox.user == "testuser"
        assert sandbox.key_file.endswith("/.ssh/id_rsa")
        assert sandbox.sandbox_type == "ssh"
        assert not sandbox._is_running
    
    def test_is_available_without_asyncssh(self):
        """Test availability check when asyncssh is not available."""
        sandbox = SSHSandbox(host="test.example.com")
        assert not sandbox.is_available
    
    def test_is_available_with_asyncssh(self):
        """Test availability check when asyncssh is available."""
        with patch.dict(sys.modules, {"asyncssh": MagicMock()}):
            sandbox = SSHSandbox(host="test.example.com")
            assert sandbox.is_available
    
    @pytest.mark.asyncio
    async def test_start_without_asyncssh(self):
        """Test start fails without asyncssh."""
        with patch.object(SSHSandbox, 'is_available', False):
            sandbox = SSHSandbox(host="test.example.com")
            
            with pytest.raises(RuntimeError, match="SSH backend not available"):
                await sandbox.start()
    
    @pytest.mark.asyncio
    async def test_start_with_mocked_connection(self):
        """Test successful start with mocked asyncssh."""
        mock_connection = AsyncMock()
        mock_asyncssh = MagicMock()
        mock_asyncssh.connect = AsyncMock(return_value=mock_connection)
        
        with patch.dict(sys.modules, {"asyncssh": mock_asyncssh}):
            
            sandbox = SSHSandbox(
                host="test.example.com",
                user="testuser",
                key_file="~/.ssh/id_rsa"
            )
            
            await sandbox.start()
            
            assert sandbox._is_running
            assert sandbox._connection == mock_connection
            mock_asyncssh.connect.assert_called_once()
            mock_connection.run.assert_called_once_with("mkdir -p /tmp/praisonai")
    
    @pytest.mark.asyncio
    async def test_stop(self):
        """Test stopping SSH connection."""
        mock_connection = MagicMock()
        mock_connection.wait_closed = AsyncMock()
        
        sandbox = SSHSandbox(host="test.example.com")
        sandbox._connection = mock_connection
        sandbox._is_running = True
        
        await sandbox.stop()
        
        assert not sandbox._is_running
        assert sandbox._connection is None
        mock_connection.close.assert_called_once()
        mock_connection.wait_closed.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_execute_python_code(self):
        """Test executing Python code via SSH."""
        mock_connection = AsyncMock()
        mock_result = MagicMock()
        mock_result.exit_status = 0
        mock_result.stdout = "Hello, World!"
        mock_result.stderr = ""
        mock_connection.run.return_value = mock_result
        
        with patch.object(SSHSandbox, 'is_available', True), \
             patch.object(SSHSandbox, 'write_file', return_value=True):
            
            sandbox = SSHSandbox(host="test.example.com")
            sandbox._connection = mock_connection
            sandbox._is_running = True
            
            result = await sandbox.execute("print('Hello, World!')", "python")
            
            assert result.status == SandboxStatus.COMPLETED
            assert result.exit_code == 0
            assert result.stdout == "Hello, World!"
            assert result.stderr == ""
            assert result.success
    
    @pytest.mark.asyncio
    async def test_execute_with_error(self):
        """Test executing code that fails."""
        mock_connection = AsyncMock()
        mock_result = MagicMock()
        mock_result.exit_status = 1
        mock_result.stdout = ""
        mock_result.stderr = "SyntaxError: invalid syntax"
        mock_connection.run.return_value = mock_result
        
        with patch.object(SSHSandbox, 'is_available', True), \
             patch.object(SSHSandbox, 'write_file', return_value=True):
            
            sandbox = SSHSandbox(host="test.example.com")
            sandbox._connection = mock_connection
            sandbox._is_running = True
            
            result = await sandbox.execute("invalid python code", "python")
            
            assert result.status == SandboxStatus.FAILED
            assert result.exit_code == 1
            assert not result.success
    
    @pytest.mark.asyncio
    async def test_run_command(self):
        """Test running shell command."""
        mock_connection = AsyncMock()
        mock_result = MagicMock()
        mock_result.exit_status = 0
        mock_result.stdout = "total 4"
        mock_result.stderr = ""
        mock_connection.run.return_value = mock_result
        
        sandbox = SSHSandbox(host="test.example.com")
        sandbox._connection = mock_connection
        sandbox._is_running = True
        
        result = await sandbox.run_command("ls -la")
        
        assert result.status == SandboxStatus.COMPLETED
        assert result.exit_code == 0
        assert result.stdout == "total 4"
    
    @pytest.mark.asyncio
    async def test_write_file(self):
        """Test writing file to remote server."""
        mock_connection = MagicMock()
        mock_connection.run = AsyncMock()
        mock_sftp = MagicMock()
        mock_file = AsyncMock()
        file_ctx = AsyncMock()
        file_ctx.__aenter__.return_value = mock_file
        mock_sftp.open.return_value = file_ctx
        sftp_ctx = AsyncMock()
        sftp_ctx.__aenter__.return_value = mock_sftp
        mock_connection.start_sftp_client.return_value = sftp_ctx
        
        sandbox = SSHSandbox(host="test.example.com")
        sandbox._connection = mock_connection
        sandbox._is_running = True
        
        success = await sandbox.write_file("/tmp/test.py", "print('Hello')")
        
        assert success
        mock_connection.run.assert_called_once_with("mkdir -p /tmp")
        mock_file.write.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_read_file(self):
        """Test reading file from remote server."""
        mock_connection = MagicMock()
        mock_sftp = MagicMock()
        mock_file = AsyncMock()
        mock_file.read.return_value = b"print('Hello')"
        file_ctx = AsyncMock()
        file_ctx.__aenter__.return_value = mock_file
        mock_sftp.open.return_value = file_ctx
        sftp_ctx = AsyncMock()
        sftp_ctx.__aenter__.return_value = mock_sftp
        mock_connection.start_sftp_client.return_value = sftp_ctx
        
        sandbox = SSHSandbox(host="test.example.com")
        sandbox._connection = mock_connection
        sandbox._is_running = True
        
        content = await sandbox.read_file("/tmp/test.py")
        
        assert content == "print('Hello')"
    
    def test_get_status(self):
        """Test getting sandbox status."""
        sandbox = SSHSandbox(
            host="test.example.com",
            user="testuser",
            port=2222
        )
        
        status = sandbox.get_status()
        
        assert status["type"] == "ssh"
        assert status["host"] == "test.example.com"
        assert status["user"] == "testuser"
        assert status["port"] == 2222
        assert not status["running"]
    
    @pytest.mark.asyncio
    async def test_cleanup(self):
        """Test cleanup operation."""
        mock_connection = AsyncMock()
        
        sandbox = SSHSandbox(host="test.example.com")
        sandbox._connection = mock_connection
        sandbox._is_running = True
        
        await sandbox.cleanup()
        
        mock_connection.run.assert_called_once_with("rm -rf /tmp/praisonai/*")
    
    def test_get_file_extension(self):
        """Test file extension mapping."""
        sandbox = SSHSandbox(host="test.example.com")
        
        assert sandbox._get_file_extension("python") == "py"
        assert sandbox._get_file_extension("bash") == "sh"
        assert sandbox._get_file_extension("javascript") == "js"
        assert sandbox._get_file_extension("unknown") == "txt"
    
    def test_build_command(self):
        """Test command building for different languages."""
        sandbox = SSHSandbox(host="test.example.com")
        
        # Test Python command
        cmd = sandbox._build_command("python", "/tmp/test.py", None, None)
        assert "python3 /tmp/test.py" in cmd
        
        # Test with environment variables
        env = {"TEST_VAR": "value"}
        cmd = sandbox._build_command("python", "/tmp/test.py", None, env)
        assert "/usr/bin/env TEST_VAR=value" in cmd
        
        # Test with resource limits
        limits = ResourceLimits(timeout_seconds=30, memory_mb=256)
        cmd = sandbox._build_command("python", "/tmp/test.py", limits, None)
        assert f"{SSHSandbox._TIMEOUT_CMD} 30" in cmd
        assert "ulimit -v 262144" in cmd  # 256MB * 1024KB


class _LocalShell:
    """Stands in for the SSH connection and runs the commands on this computer."""

    async def run(self, command):
        process = await asyncio.create_subprocess_shell(
            command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, stderr = await process.communicate()
        except asyncio.CancelledError:
            process.kill()
            await process.communicate()
            raise
        return SimpleNamespace(
            exit_status=process.returncode, stdout=stdout.decode(), stderr=stderr.decode())


@pytest.fixture
def local_ssh(tmp_path):
    sandbox = SSHSandbox(host="test.example.com", working_dir=str(tmp_path))
    sandbox._connection = _LocalShell()
    sandbox._is_running = True
    return sandbox


needs_shell = pytest.mark.skipif(
    os.name != "posix" or shutil.which("timeout") is None, reason="needs a shell and timeout")
LIMITS = [None, ResourceLimits(timeout_seconds=20)]


@needs_shell
@pytest.mark.asyncio
@pytest.mark.parametrize("limits", LIMITS)
@pytest.mark.parametrize("value", ["1", "it's a \"b\" $HOME; echo x"])
async def test_run_command_passes_the_variables(local_ssh, limits, value):
    result = await local_ssh.run_command(["printenv", "A"], limits=limits, env={"A": value, "B": "2"})
    assert (result.status, result.stdout) == (SandboxStatus.COMPLETED, value + "\n")


@needs_shell
@pytest.mark.asyncio
@pytest.mark.parametrize("limits", LIMITS)
async def test_variables_reach_every_part_of_a_shell_command(local_ssh, limits):
    result = await local_ssh.run_command(
        "echo $A && printenv A", limits=limits, env={"A": "1"}, shell=True)
    assert result.stdout == "1\n1\n"


@needs_shell
@pytest.mark.asyncio
@pytest.mark.parametrize("limits", LIMITS)
async def test_execute_file_passes_the_variables(local_ssh, tmp_path, limits):
    script = tmp_path / "show it.sh"
    script.write_text('#!/bin/sh\necho "$A-$1"\n')
    script.chmod(0o755)
    result = await local_ssh.execute_file(str(script), args=["x y"], limits=limits, env={"A": "1"})
    assert result.stdout == "1-x y\n"


@needs_shell
@pytest.mark.asyncio
async def test_bad_variable_name_is_a_failed_result(local_ssh, tmp_path):
    env = {"A; touch bad": "1"}
    for result in (
        await local_ssh.run_command("true", env=env),
        await local_ssh.execute_file("/bin/true", env=env),
    ):
        assert result.status == SandboxStatus.FAILED
        assert result.error == "Invalid environment variable name: A; touch bad"
    assert not list(tmp_path.iterdir())


@needs_shell
@pytest.mark.asyncio
async def test_time_limit_is_reported(local_ssh, tmp_path):
    script = tmp_path / "slow.sh"
    script.write_text("#!/bin/sh\nsleep 5\n")
    script.chmod(0o755)
    limits = ResourceLimits(timeout_seconds=1)
    for result in (
        await local_ssh.run_command("sleep 5", limits=limits),
        await local_ssh.execute_file(str(script), limits=limits),
    ):
        assert result.status == SandboxStatus.TIMEOUT
        assert result.error == "Command timed out after 1s"
        assert result.duration_seconds < 4


@pytest.mark.asyncio
@pytest.mark.parametrize("elapsed, status", [(30, SandboxStatus.TIMEOUT), (1, SandboxStatus.FAILED)])
async def test_code_124_is_a_time_limit_only_when_the_time_has_passed(
    local_ssh, monkeypatch, elapsed, status
):
    clock = iter([100.0, 100.0 + elapsed])
    monkeypatch.setattr("praisonai_sandbox.ssh.time", SimpleNamespace(
        time=time.time, monotonic=lambda: next(clock)))
    local_ssh._connection = AsyncMock()
    local_ssh._connection.run.return_value = SimpleNamespace(exit_status=124, stdout="", stderr="")
    result = await local_ssh.run_command("make", limits=ResourceLimits(timeout_seconds=30))
    assert result.status == status


@pytest.mark.asyncio
async def test_lost_connection_without_a_limit_is_a_failure(local_ssh):
    local_ssh._connection = AsyncMock()
    local_ssh._connection.run.side_effect = asyncio.TimeoutError("connection timed out")
    result = await local_ssh.run_command("true")
    assert (result.status, result.error) == (SandboxStatus.FAILED, "connection timed out")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limits",
    [ResourceLimits(timeout_seconds=30), ResourceLimits(timeout_seconds=0)],
)
async def test_lost_connection_with_a_limit_is_a_failure(local_ssh, limits):
    local_ssh._connection = AsyncMock()
    local_ssh._connection.run.side_effect = asyncio.TimeoutError("connection timed out")

    res_cmd = await local_ssh.run_command("true", limits=limits)
    assert (res_cmd.status, res_cmd.error) == (SandboxStatus.FAILED, "connection timed out")

    res_file = await local_ssh.execute_file("/bin/true", limits=limits)
    assert (res_file.status, res_file.error) == (SandboxStatus.FAILED, "connection timed out")

    with patch.object(SSHSandbox, "write_file", AsyncMock(return_value=True)):
        res_exec = await local_ssh.execute("print(1)", "python", limits=limits)
    assert (res_exec.status, res_exec.error) == (SandboxStatus.FAILED, "connection timed out")


@pytest.mark.asyncio
async def test_wait_timeout_still_classified_as_command_timeout(local_ssh):
    async def hang(_cmd):
        await asyncio.sleep(5)

    local_ssh._connection = SimpleNamespace(run=hang)
    limits = ResourceLimits(timeout_seconds=0.1)

    res_cmd = await local_ssh.run_command("sleep 5", limits=limits)
    assert res_cmd.status == SandboxStatus.TIMEOUT
    assert res_cmd.error == "Command timed out after 0.1s"

    res_file = await local_ssh.execute_file("/bin/sleep", args=["5"], limits=limits)
    assert res_file.status == SandboxStatus.TIMEOUT
    assert res_file.error == "Command timed out after 0.1s"


@needs_shell
@pytest.mark.asyncio
@pytest.mark.parametrize("limits", LIMITS)
async def test_a_path_of_the_caller_does_not_hide_the_wrappers(local_ssh, limits):
    result = await local_ssh.run_command(["/bin/echo", "ok"], limits=limits, env={"PATH": "/nonexistent"})
    assert (result.status, result.stdout) == (SandboxStatus.COMPLETED, "ok\n")


@pytest.mark.asyncio
async def test_list_files_survives_unreadable_directory_exit_code():
    mock_connection = AsyncMock()
    mock_connection.run.return_value = SimpleNamespace(
        exit_status=1,
        stdout="/a b/x.txt\n/a b/sub/y.txt\n",
        stderr="find: '/a b/root': Permission denied\n",
    )
    sandbox = SSHSandbox(host="test.example.com")
    sandbox._connection = mock_connection
    sandbox._is_running = True

    files = await sandbox.list_files("/a b")

    assert files == ["/a b/x.txt", "/a b/sub/y.txt"]
    mock_connection.run.assert_called_once_with("find '/a b' -type f")


@pytest.mark.asyncio
async def test_list_files_preserves_spaces_and_handles_empty_or_error():
    mock_connection = AsyncMock()
    sandbox = SSHSandbox(host="test.example.com")
    sandbox._connection = mock_connection
    sandbox._is_running = True

    mock_connection.run.return_value = SimpleNamespace(
        exit_status=0,
        stdout="/dir/a.txt\n/dir/trailing \n",
        stderr="",
    )
    assert await sandbox.list_files("/dir") == ["/dir/a.txt", "/dir/trailing "]

    mock_connection.run.return_value = SimpleNamespace(
        exit_status=1,
        stdout="",
        stderr="find: '/missing': No such file or directory\n",
    )
    assert await sandbox.list_files("/missing") == []

    mock_connection.run.return_value = SimpleNamespace(exit_status=0, stdout=None, stderr="")
    assert await sandbox.list_files("/empty") == []

    mock_connection.run.side_effect = RuntimeError("connection lost")
    assert await sandbox.list_files("/dir") == []


@pytest.mark.asyncio
async def test_list_files_does_not_split_on_non_newline_line_breaks():
    mock_connection = AsyncMock()
    expected = [
        "/dir/car\rreturn.txt",
        "/dir/line\u2028sep.txt",
        "/dir/vert\vtab.txt",
        "/dir/form\ffeed.txt",
        " /dir/leading ",
    ]
    mock_connection.run.return_value = SimpleNamespace(
        exit_status=0,
        stdout="\n".join(expected) + "\n",
        stderr="",
    )
    sandbox = SSHSandbox(host="test.example.com")
    sandbox._connection = mock_connection
    sandbox._is_running = True

    assert await sandbox.list_files("/dir") == expected


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0,
    reason="needs non-root POSIX permissions",
)
@pytest.mark.asyncio
async def test_list_files_survives_unreadable_subdir_locally(local_ssh, tmp_path):
    (tmp_path / "a.txt").write_text("")
    (tmp_path / ".hidden").write_text("")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o000)

    try:
        files = await local_ssh.list_files(str(tmp_path))
    finally:
        locked.chmod(0o755)

    assert sorted(files) == sorted([
        str(tmp_path / ".hidden"),
        str(tmp_path / "a.txt"),
        str(tmp_path / "sub" / "b.txt"),
    ])


@pytest.mark.skipif(os.name != "posix", reason="needs POSIX find")
@pytest.mark.asyncio
async def test_list_files_returns_all_files_beyond_100(local_ssh, tmp_path):
    for i in range(120):
        (tmp_path / f"f{i:03d}.txt").write_text("")

    files = await local_ssh.list_files(str(tmp_path))

    assert len(files) == 120


@pytest.mark.asyncio
async def test_caller_cancel_during_timeout_cleanup_is_not_converted_to_timeout(local_ssh):
    """Caller CancelledError arriving while awaiting a cancelled child task must propagate."""
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def slow_cancel_run(_cmd):
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cleanup_started.set()
            await release_cleanup.wait()
            raise

    local_ssh._connection = SimpleNamespace(run=slow_cancel_run)
    limits = ResourceLimits(timeout_seconds=0.05)

    outer = asyncio.create_task(local_ssh.run_command("sleep 5", limits=limits))
    await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)

    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer

    release_cleanup.set()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_caller_cancel_during_timeout_teardown_error_never_logs_unretrieved_exception(local_ssh):
    """#9107: If outer caller cancels during timeout cleanup and SSH teardown raises, no unretrieved task exception is logged."""
    import gc

    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    loop_errors = []

    loop = asyncio.get_running_loop()
    prev_handler = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))

    async def failing_cancel_run(_cmd):
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cleanup_started.set()
            await release_cleanup.wait()
            raise RuntimeError("ssh teardown transport error")

    local_ssh._connection = SimpleNamespace(run=failing_cancel_run)
    limits = ResourceLimits(timeout_seconds=0.05)

    try:
        outer = asyncio.create_task(local_ssh.run_command("sleep 5", limits=limits))
        await asyncio.wait_for(cleanup_started.wait(), timeout=2.0)

        outer.cancel()
        with pytest.raises(asyncio.CancelledError):
            await outer

        release_cleanup.set()
        await asyncio.sleep(0.05)
        gc.collect()
    finally:
        loop.set_exception_handler(prev_handler)

    assert loop_errors == [], f"Unexpected unretrieved task exceptions: {loop_errors}"


@pytest.mark.asyncio
async def test_ssh_wrappers_use_absolute_paths_and_system_path_first_timeout():
    sandbox = SSHSandbox(host="test.example.com")
    sandbox._is_running = True

    assert sandbox._env_prefix({"A": "1"}).startswith("/usr/bin/env ")

    built = sandbox._build_command(
        "python",
        "/tmp/test.py",
        ResourceLimits(timeout_seconds=30),
        {"A": "1"},
    )
    assert "/usr/bin/env A=1 python3 /tmp/test.py" in built
    assert "PATH=/usr/bin:/bin" in built
    assert not built.startswith("timeout ")

    mock_conn = AsyncMock()
    mock_conn.run.return_value = SimpleNamespace(exit_status=0, stdout="", stderr="")
    sandbox._connection = mock_conn

    await sandbox.run_command("echo hi", limits=ResourceLimits(timeout_seconds=10))
    cmd_timeout_no_env = mock_conn.run.call_args_list[-1].args[0]
    assert " /bin/sh -c " in cmd_timeout_no_env
    assert " sh -c " not in cmd_timeout_no_env
    assert "PATH=/usr/bin:/bin" in cmd_timeout_no_env

    await sandbox.run_command(
        "echo hi",
        limits=ResourceLimits(timeout_seconds=10),
        env={"PATH": "/tmp/evil"},
    )
    cmd_timeout_with_env = mock_conn.run.call_args_list[-1].args[0]
    assert "/usr/bin/env PATH=/tmp/evil /bin/sh -c " in cmd_timeout_with_env
    assert "PATH=/usr/bin:/bin" in cmd_timeout_with_env

    await sandbox.run_command("echo hi", env={"PATH": "/tmp/evil"})
    cmd_env_only = mock_conn.run.call_args_list[-1].args[0]
    assert "/usr/bin/env PATH=/tmp/evil /bin/sh -c " in cmd_env_only


@needs_shell
@pytest.mark.asyncio
@pytest.mark.parametrize("limits", LIMITS)
async def test_shadowed_sh_and_env_in_path_do_not_hijack_wrappers(
    local_ssh, tmp_path, monkeypatch, limits
):
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    for name in ("sh", "env"):
        shim = fakebin / name
        shim.write_text("#!/bin/sh\necho HIJACKED\nexit 99\n")
        shim.chmod(0o755)

    custom_path = f"{fakebin}:{os.environ.get('PATH', '')}"
    monkeypatch.setenv("PATH", custom_path)

    result = await local_ssh.run_command(
        ["/bin/echo", "ok"], limits=limits, env={"A": "1"}
    )
    assert (result.status, result.stdout) == (SandboxStatus.COMPLETED, "ok\n")
    assert "HIJACKED" not in result.stdout
    assert "HIJACKED" not in result.stderr

    if limits is not None:
        # Also verify without env (previously used bare `sh`) and that child PATH is untouched.
        res_no_env = await local_ssh.run_command(
            'printf %s "$PATH"', limits=limits, shell=True
        )
        assert res_no_env.status == SandboxStatus.COMPLETED
        assert res_no_env.stdout == custom_path


# The three ways to run something build their result the same way (DUP-PKG-05).
# The remote call is a mock, so these need no shell and no connection.
METHODS = ["execute", "execute_file", "run_command"]


@pytest.fixture
def mocked_ssh(monkeypatch):
    sandbox = SSHSandbox(host="test.example.com", working_dir="/w")
    sandbox._is_running = True
    sandbox._connection = AsyncMock()
    monkeypatch.setattr(sandbox, "write_file", AsyncMock(return_value=True))
    monkeypatch.setattr(sandbox, "_run_command_with_limits", AsyncMock(
        return_value=SimpleNamespace(exit_status=0, stdout="out", stderr="err")))
    return sandbox


def _call(sandbox, method):
    if method == "execute":
        return sandbox.execute("print(1)"), {"language": "python"}
    if method == "execute_file":
        return sandbox.execute_file("/a b.sh"), {"file": "/a b.sh"}
    return sandbox.run_command(["echo", "x y"]), {"command": ["echo", "x y"]}


def _fields(result):
    """Every field except the id and the times, which differ from run to run."""
    assert result.execution_id
    assert result.duration_seconds == pytest.approx(result.completed_at - result.started_at, abs=0.1)
    data = result.to_dict()
    for name in ("execution_id", "started_at", "completed_at", "duration_seconds"):
        del data[name]
    return data


def _expected(metadata, **fields):
    return {
        "status": "failed", "exit_code": None, "stdout": "", "stderr": "", "error": None,
        "metadata": {"host": "test.example.com", **metadata}, **fields,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("code, status", [(0, "completed"), (3, "failed")])
async def test_result_of_an_exit_code(mocked_ssh, method, code, status):
    mocked_ssh._run_command_with_limits.return_value.exit_status = code
    call, metadata = _call(mocked_ssh, method)
    assert _fields(await call) == _expected(
        metadata, status=status, exit_code=code, stdout="out", stderr="err")


@pytest.mark.asyncio
@pytest.mark.parametrize("method", METHODS)
async def test_result_of_an_error(mocked_ssh, method):
    mocked_ssh._run_command_with_limits.side_effect = RuntimeError("boom")
    call, metadata = _call(mocked_ssh, method)
    assert _fields(await call) == _expected(metadata, error="boom")


@pytest.mark.asyncio
@pytest.mark.parametrize("method, text", [
    ("execute", "Execution timed out"),
    ("execute_file", "Command timed out after 1s"),
    ("run_command", "Command timed out after 1s"),
])
async def test_result_of_a_time_limit(mocked_ssh, method, text):
    mocked_ssh._run_command_with_limits.side_effect = _CommandTimeoutError(
        "Command timed out after 1s")
    call, metadata = _call(mocked_ssh, method)
    assert _fields(await call) == _expected(metadata, status="timeout", error=text)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("boom"), _CommandTimeoutError("late")])
async def test_execute_removes_its_file_after_a_failure(mocked_ssh, error):
    mocked_ssh._run_command_with_limits.side_effect = error
    result = await mocked_ssh.execute("print(1)")
    remote_file = f"/w/exec_{result.execution_id}.py"
    mocked_ssh.write_file.assert_awaited_once_with(remote_file, "print(1)")
    mocked_ssh._connection.run.assert_awaited_once_with(f"rm -f {remote_file}")


@pytest.mark.asyncio
@pytest.mark.parametrize("call", [
    lambda s: s.execute_file("/x.sh", args=[1]),
    lambda s: s.run_command(["echo", 1]),
    lambda s: s.run_command(["echo", 1], shell=True),
    lambda s: s.execute("print(1)", env={"A B": "1"}),
])
async def test_a_command_that_cannot_be_built_is_a_failed_result(mocked_ssh, call):
    result = await call(mocked_ssh)
    assert (result.status, result.exit_code) == (SandboxStatus.FAILED, None)
    assert result.error
    mocked_ssh._run_command_with_limits.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("command, shell, sent", [
    (["echo", "a b", "$HOME"], True, "echo 'a b' '$HOME'"),
    (["echo", "a b", "$HOME"], False, "echo 'a b' '$HOME'"),
    ("echo $A && ls", True, "echo $A && ls"),
    ("echo $A && ls", False, "echo '$A' '&&' ls"),
    ("echo 'open", False, "'echo '\"'\"'open'"),
])
async def test_run_command_sends_this_command(mocked_ssh, command, shell, sent):
    limits, env = ResourceLimits(timeout_seconds=7), {"A": "1"}
    await mocked_ssh.run_command(command, limits=limits, env=env, shell=shell)
    mocked_ssh._run_command_with_limits.assert_awaited_once_with(sent, limits, "/w", env)
    mocked_ssh._run_command_with_limits.reset_mock()
    await mocked_ssh.run_command(command, working_dir="/other", shell=shell)
    mocked_ssh._run_command_with_limits.assert_awaited_once_with(sent, None, "/other", None)


@pytest.mark.asyncio
async def test_execute_file_and_execute_send_this_command(mocked_ssh):
    limits, env = ResourceLimits(timeout_seconds=7), {"A": "1"}
    await mocked_ssh.execute_file("/a b.sh", args=["x y"], limits=limits, env=env)
    mocked_ssh._run_command_with_limits.assert_awaited_once_with(
        "'/a b.sh' 'x y'", limits, "/w", env)
    mocked_ssh._run_command_with_limits.reset_mock()
    result = await mocked_ssh.execute("print(1)", limits=limits, env=env, working_dir="/other")
    mocked_ssh._run_command_with_limits.assert_awaited_once_with(
        mocked_ssh._build_command("python", f"/w/exec_{result.execution_id}.py", limits, env),
        limits, "/other")


@pytest.mark.asyncio
async def test_all_three_methods_build_the_result_in_one_place(mocked_ssh, monkeypatch):
    built = object()
    collect = AsyncMock(return_value=built)
    monkeypatch.setattr(mocked_ssh, "_collect", collect)
    for method in METHODS:
        call, _ = _call(mocked_ssh, method)
        assert await call is built
    assert collect.await_count == len(METHODS)
