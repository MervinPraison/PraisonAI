"""
Modal Sandbox implementation for PraisonAI.

Provides serverless code execution on Modal's cloud platform.
"""

from __future__ import annotations

import logging
import shlex
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Union

from praisonaiagents.sandbox import (
    SandboxConfig,
    SandboxResult,
    SandboxStatus,
    ResourceLimits,
)

logger = logging.getLogger(__name__)
TIMEOUT_EXIT_CODE = 124



def _modal_scaling_kwargs() -> dict:
    """Scaling arguments spelled for whichever Modal SDK is installed.

    ``allow_concurrent_inputs`` became ``max_concurrent_inputs`` and
    ``keep_warm`` became ``min_containers`` on 2025-02-24. The old names now
    raise a DeprecationError rather than warning, so hardcoding either spelling
    breaks half the installed base.
    """
    import inspect

    try:
        import modal

        params = inspect.signature(modal.App.function).parameters
    except Exception:  # pragma: no cover - fall back to the current spelling
        return {"min_containers": 1, "max_concurrent_inputs": 10}

    kwargs = {}
    kwargs["min_containers" if "min_containers" in params else "keep_warm"] = 1
    if "max_concurrent_inputs" in params:
        kwargs["max_concurrent_inputs"] = 10
    elif "allow_concurrent_inputs" in params:
        kwargs["allow_concurrent_inputs"] = 10
    return kwargs


def _modal_base_image(reference: str):
    """Build the Modal image, only grafting Python on when it is missing.

    ``add_python=`` installs a Python into an image that has none. Passing it
    for an image that already ships one -- the default here is ``python:3.11``
    -- makes the build fail, so `run_in="modal"` died during image build.
    """
    import modal

    name = (reference or "").lower()
    already_has_python = name.startswith("python:") or "/python:" in name
    if already_has_python:
        return modal.Image.from_registry(reference)
    return modal.Image.from_registry(reference, add_python="3.11")

class ModalSandbox:
    """Modal-based sandbox for serverless code execution.
    
    Executes code on Modal's serverless GPU platform with automatic scaling
    and resource management.
    
    Example:
        from praisonai_sandbox import ModalSandbox
        
        sandbox = ModalSandbox(gpu="A100")
        result = await sandbox.execute("import torch; print(torch.cuda.is_available())")
        print(result.stdout)  # True
    
    Requires: modal package (install with pip install praisonai[modal])
    """
    
    def __init__(
        self,
        gpu: Optional[str] = None,
        image: Optional[str] = None,
        timeout: int = 300,
        app_name: Optional[str] = None,
        config: Optional[SandboxConfig] = None,
    ):
        """Initialize the Modal sandbox.
        
        Args:
            gpu: GPU name as Modal spells it ("T4", "A10G", "A100:2", etc.)
            image: Docker image to use as base
            timeout: Maximum execution time in seconds
            app_name: Optional Modal app name
            config: Only its security policy is read: Modal applies none, so a
                policy with limits is refused here
        """
        from ._enforce import require_remote_enforceable

        require_remote_enforceable("ModalSandbox", config)
        self.gpu = gpu
        # Default to the RUNNING interpreter's Python. A serialized function
        # is pickled locally and unpickled in the image, so the two Pythons
        # must match -- a hardcoded 3.11 image failed for anyone on 3.12 with
        # "defined with Python 3.12, but its Image has 3.11".
        self.image = image or f"python:{sys.version_info.major}.{sys.version_info.minor}"
        self.timeout = timeout
        self.app_name = app_name or f"praisonai-sandbox-{uuid.uuid4().hex[:8]}"
        
        self._app = None
        self._app_ctx = None
        self._function = None
        self._is_running = False
    
    @property
    def is_available(self) -> bool:
        """Check if Modal backend is available."""
        try:
            import modal
            return True
        except ImportError:
            return False
    
    @property
    def sandbox_type(self) -> str:
        return "modal"
    
    async def start(self) -> None:
        """Start/initialize the Modal app."""
        if self._is_running:
            return
        
        if not self.is_available:
            raise RuntimeError(
                "Modal backend not available. Install with: pip install praisonai[modal]"
            )
        
        try:
            import modal
            execution_timeout = self.timeout
            
            # Create Modal app
            self._app = modal.App(self.app_name)
            
            # Configure image
            image = _modal_base_image(self.image)
            if self.gpu:
                image = image.pip_install("torch", "numpy")
            
            # Create function for code execution
            @self._app.function(
                image=image,
                # The name goes to Modal as it is. Modal refuses a name that it
                # does not know, so nobody pays for another card by mistake.
                gpu=self.gpu or None,
                # Longer than one run may take, so a run that hits its limit
                # is still reported as a timeout, with what it printed.
                # Modal takes at most a day.
                timeout=max(self.timeout, min(self.timeout + 10, 86400)),
                # Modal renamed these on 2025-02-24 and the old spellings now
                # raise rather than warn, so `run_in="modal"` failed before the
                # sandbox was ever built. Both names are passed through a
                # compatibility shim so this works on either SDK generation.
                # The decorated function is defined inside a method, not at
                # module scope, which Modal only accepts when it is told to
                # serialise it.
                serialized=True,
                **_modal_scaling_kwargs(),
            )
            def execute_code(
                code: str,
                language: str = "python",
                env_vars: Dict[str, str] = None,
                timeout: Optional[int] = None,
                cwd: Optional[str] = None,
            ):
                """Execute code in Modal environment."""
                import logging
                import os
                import signal
                import subprocess
                import sys
                import tempfile
                import time
                execute_logger = logging.getLogger(__name__)

                extension_map = {
                    "python": "py",
                    "bash": "sh",
                    "shell": "sh",
                    "javascript": "js",
                    "java": "java",
                    "cpp": "cpp",
                    "c": "c",
                }

                interpreter_map = {
                    "python": [sys.executable],
                    "bash": ["bash"],
                    "shell": ["bash"],
                    "javascript": ["node"],
                }

                ext = extension_map.get(language.lower(), "txt")
                interpreter = interpreter_map.get(language.lower())
                execution_env = os.environ.copy()
                execution_env.update(env_vars or {})

                # Write code to temp file
                with tempfile.NamedTemporaryFile(mode="w", suffix=f".{ext}", delete=False) as f:
                    f.write(code)
                    temp_file = f.name

                try:
                    if interpreter:
                        cmd = interpreter + [temp_file]
                    else:
                        # Try to execute directly
                        os.chmod(temp_file, 0o755)
                        cmd = [temp_file]

                    # The function itself ends after execution_timeout, so a
                    # longer limit for one run can't be kept.
                    effective_timeout = min(timeout or execution_timeout, execution_timeout)
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=execution_env,
                        cwd=cwd or None,
                        start_new_session=(os.name != "nt"),
                    )

                    def kill_group(sig):
                        try:
                            os.killpg(proc.pid, sig)
                        except OSError as kill_err:
                            execute_logger.debug("Failed to send %s to pgid %s: %s", sig.name, proc.pid, kill_err)

                    def close_pipes():
                        for pipe in (proc.stdout, proc.stderr):
                            if pipe is not None:
                                try:
                                    pipe.close()
                                except OSError as close_err:
                                    execute_logger.debug("Failed to close pipe: %s", close_err)

                    try:
                        stdout, stderr = proc.communicate(timeout=effective_timeout)
                    except subprocess.TimeoutExpired as e:
                        # What was printed so far is None or bytes, even with text=True
                        def as_text(output):
                            if isinstance(output, bytes):
                                return output.decode("utf-8", "replace")
                            return output or ""

                        def wait_pgrp_gone(deadline):
                            while True:
                                try:
                                    os.killpg(proc.pid, 0)
                                except ProcessLookupError:
                                    return True
                                except OSError as probe_err:
                                    execute_logger.debug("Failed to probe pgid %s: %s", proc.pid, probe_err)
                                    return True
                                remaining = deadline - time.monotonic()
                                if remaining <= 0:
                                    return False
                                time.sleep(min(0.05, remaining))

                        def drain_bounded(drain_timeout):
                            try:
                                return proc.communicate(timeout=drain_timeout)
                            except subprocess.TimeoutExpired as drain_exc:
                                close_pipes()
                                proc.poll()
                                return drain_exc.stdout, drain_exc.stderr

                        out, err = e.stdout, e.stderr
                        if os.name != "nt":
                            grace_deadline = time.monotonic() + 2.0
                            kill_group(signal.SIGTERM)
                            try:
                                final_out, final_err = proc.communicate(timeout=2)
                            except subprocess.TimeoutExpired as grace_exc:
                                out, err = grace_exc.stdout or out, grace_exc.stderr or err
                                kill_group(signal.SIGKILL)
                                final_out, final_err = drain_bounded(1)
                                wait_pgrp_gone(time.monotonic() + 0.5)
                            else:
                                # Pipes may hit EOF as soon as the direct child exits even
                                # while closed-pipe grandchildren remain alive in the pgrp.
                                if not wait_pgrp_gone(grace_deadline):
                                    kill_group(signal.SIGKILL)
                                    wait_pgrp_gone(time.monotonic() + 0.5)
                        else:
                            try:
                                proc.kill()
                            except OSError as kill_err:
                                execute_logger.debug("Failed to kill process %s: %s", proc.pid, kill_err)
                            final_out, final_err = drain_bounded(1)

                        return {
                            "exit_code": TIMEOUT_EXIT_CODE,
                            "stdout": as_text(final_out or out),
                            "stderr": as_text(final_err or err),
                            "error": f"Execution timed out after {e.timeout}s",
                        }
                    except BaseException:
                        if os.name != "nt":
                            kill_group(signal.SIGKILL)
                        else:
                            try:
                                proc.kill()
                            except OSError as kill_err:
                                execute_logger.debug("Failed to kill process %s: %s", proc.pid, kill_err)
                        close_pipes()
                        proc.poll()
                        raise

                    return {
                        "exit_code": proc.returncode,
                        "stdout": stdout,
                        "stderr": stderr,
                    }
                except Exception as e:
                    return {
                        "exit_code": 1,
                        "stdout": "",
                        "stderr": str(e),
                    }
                finally:
                    # Clean up temp file
                    try:
                        os.unlink(temp_file)
                    except OSError as e:
                        execute_logger.debug(
                            f"Failed to remove temporary file {temp_file}: {e}"
                        )
            
            self._function = execute_code
            # Enter the app context and hold it. A Modal function only carries
            # the metadata it needs to run while its App is running, so
            # defining the function and then calling .remote() outside a
            # running app failed with "Function has not been hydrated".
            self._app_ctx = self._app.run()
            try:
                await self._app_ctx.__aenter__()
            except AttributeError:          # older SDKs expose a sync context
                self._app_ctx.__enter__()

            self._is_running = True
            logger.info(f"Modal sandbox initialized with app: {self.app_name}")
            
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Modal sandbox: {e}")
    
    async def stop(self) -> None:
        """Stop/cleanup the Modal app."""
        ctx, self._app_ctx = getattr(self, "_app_ctx", None), None
        if ctx is not None:
            try:
                try:
                    await ctx.__aexit__(None, None, None)
                except AttributeError:
                    ctx.__exit__(None, None, None)
            except Exception as exc:  # pragma: no cover - teardown must be quiet
                logger.debug("Modal app context did not close cleanly: %s", exc)
        self._app = None
        self._function = None
        self._is_running = False
        logger.info("Modal sandbox stopped")
    
    async def execute(
        self,
        code: str,
        language: str = "python",
        limits: Optional[ResourceLimits] = None,
        env: Optional[Dict[str, str]] = None,
        working_dir: Optional[str] = None,
    ) -> SandboxResult:
        """Execute code on Modal platform.
        
        Args:
            code: Code to execute
            language: Programming language (python, bash, etc.)
            limits: Resource limits. Only timeout_seconds is used, up to the
                timeout of the constructor
            env: Environment variables
            working_dir: Working directory in the container
            
        Returns:
            Execution result
        """
        if not self._is_running:
            await self.start()
        
        execution_id = str(uuid.uuid4())
        started_at = time.time()
        
        try:
            # Call Modal function
            result = await self._function.remote.aio(
                code=code,
                language=language,
                env_vars=env or {},
                timeout=limits.timeout_seconds if limits else None,
                cwd=working_dir,
            )
            
            completed_at = time.time()
            duration = completed_at - started_at
            
            # Only a time limit sets "error". A script may end with code 124 too.
            error = result.get("error")
            if error:
                status = SandboxStatus.TIMEOUT
            elif result["exit_code"] == 0:
                status = SandboxStatus.COMPLETED
            else:
                status = SandboxStatus.FAILED
            
            return SandboxResult(
                execution_id=execution_id,
                status=status,
                exit_code=result["exit_code"],
                stdout=result["stdout"],
                stderr=result["stderr"],
                error=error,
                duration_seconds=duration,
                started_at=started_at,
                completed_at=completed_at,
                metadata={
                    "platform": "modal",
                    "gpu": self.gpu,
                    "language": language,
                    "app_name": self.app_name,
                }
            )
            
        except Exception as e:
            error_msg = str(e)
            status = SandboxStatus.TIMEOUT if "timeout" in error_msg.lower() else SandboxStatus.FAILED
            
            return SandboxResult(
                execution_id=execution_id,
                status=status,
                error=error_msg,
                started_at=started_at,
                completed_at=time.time(),
                duration_seconds=time.time() - started_at,
                metadata={
                    "platform": "modal",
                    "gpu": self.gpu,
                    "language": language,
                    "app_name": self.app_name,
                }
            )
    
    async def execute_file(
        self,
        file_path: str,
        args: Optional[List[str]] = None,
        limits: Optional[ResourceLimits] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        """Execute a file on Modal platform.
        
        Note: File must be uploaded to Modal first via write_file.
        """
        # Read file content and execute it
        content = await self.read_file(file_path)
        if content is None:
            return SandboxResult(
                execution_id=str(uuid.uuid4()),
                status=SandboxStatus.FAILED,
                error=(
                    f"Modal sandbox has no file storage, so {file_path} cannot "
                    "be read. write_file() cannot persist it either; pass the "
                    "code to execute() instead."
                ),
                started_at=time.time(),
                completed_at=time.time(),
            )
        
        from ._shell import is_shell_script

        # Determine language from file extension
        language = "python"
        if is_shell_script(file_path):
            language = "bash"
        elif file_path.endswith('.js'):
            language = "javascript"
        elif file_path.endswith('.java'):
            language = "java"
        
        return await self.execute(content, language, limits, env)
    
    async def run_command(
        self,
        command: Union[str, List[str]],
        limits: Optional[ResourceLimits] = None,
        env: Optional[Dict[str, str]] = None,
        working_dir: Optional[str] = None,
    ) -> SandboxResult:
        """Run a shell command on Modal platform."""
        if isinstance(command, list):
            command = shlex.join(command)
        
        return await self.execute(command, "bash", limits, env, working_dir)
    
    async def write_file(
        self,
        path: str,
        content: Union[str, bytes],
    ) -> bool:
        """Not supported: Modal functions here are stateless.

        This used to log a warning and `return True`, while writing nothing.
        SandboxProtocol documents the return as "True if successful", so every
        caller was told a write had happened. Callers that branch on the result
        (`if not await sandbox.write_file(...)`) were handed the wrong answer,
        turning a recoverable failure into a silent one -- and execute_file(),
        which is built on read_file(), then failed with "File not found" for a
        file the caller had been told was written.

        Persisting here needs Modal Volumes; until that exists, False is the
        truthful answer, and callers that check the return value already handle
        it.
        """
        logger.warning(
            "Modal sandbox cannot persist files: write_file(%s) stored nothing. "
            "Pass the code to execute() directly, or use a sandbox backend with "
            "file storage (docker, subprocess, ssh).",
            path,
        )
        return False
    
    async def read_file(
        self,
        path: str,
    ) -> Optional[Union[str, bytes]]:
        """Read a file (not supported in stateless Modal functions)."""
        logger.warning("Modal sandbox read_file is not supported for stateless functions")
        return None
    
    async def list_files(
        self,
        path: str = "/",
    ) -> List[str]:
        """List files (not supported in stateless Modal functions)."""
        logger.warning("Modal sandbox list_files is not supported for stateless functions")
        return []
    
    def get_status(self) -> Dict[str, Any]:
        """Get Modal sandbox status information."""
        return {
            "available": self.is_available,
            "type": self.sandbox_type,
            "running": self._is_running,
            "gpu": self.gpu,
            "image": self.image,
            "app_name": self.app_name,
            "timeout": self.timeout,
        }
    
    async def cleanup(self) -> None:
        """Clean up Modal resources."""
        # Modal automatically cleans up after function execution
        logger.info("Modal sandbox cleanup - automatic resource cleanup by platform")
    
    async def reset(self) -> None:
        """Reset sandbox to initial state."""
        # Modal functions are stateless, so reset is automatic
        logger.info("Modal sandbox reset - functions are stateless by default")
