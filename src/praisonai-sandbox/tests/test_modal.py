"""
Unit tests for Modal Sandbox implementation.
"""

import pytest
import subprocess
import sys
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
    done = subprocess.CompletedProcess([], 0, "", "")
    with patch("subprocess.run", return_value=done) as run:
        await sandbox.execute("pass", limits=limits)
    assert run.call_args.kwargs["timeout"] == expected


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
    done = subprocess.CompletedProcess([], 0, "", "")
    with patch("subprocess.run", return_value=done) as run:
        await sandbox.execute("pass", limits=limits)
    assert run.call_args.kwargs["timeout"] == expected
