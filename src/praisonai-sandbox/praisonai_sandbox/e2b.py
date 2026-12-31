"""
E2B Sandbox implementation for PraisonAI.

Provides isolated code execution using E2B cloud VMs.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shlex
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


class E2BSandbox:
    """E2B cloud sandbox for safe code execution.
    
    Executes code in isolated E2B cloud VMs with full filesystem access.
    
    Example:
        import os
        from praisonai_sandbox import E2BSandbox
        
        os.environ["E2B_API_KEY"] = "your-api-key"
        sandbox = E2BSandbox()
        result = await sandbox.execute("print('Hello, World!')")
        print(result.stdout)  # Hello, World!
    
    Requires: 
        - pip install e2b-code-interpreter  
        - E2B_API_KEY environment variable
    """
    
    def __init__(self, config: Optional[SandboxConfig] = None):
        """Initialize the E2B sandbox.
        
        Args:
            config: Optional sandbox configuration
        """
        self.config = config or SandboxConfig.e2b()
        from ._enforce import require_remote_enforceable

        require_remote_enforceable("E2BSandbox", self.config)
        self._sandbox = None
        self._contexts: Dict[str, Any] = {}
        self._is_running = False
        
    @property
    def is_available(self) -> bool:
        """Check if E2B is available."""
        try:
            import importlib
            importlib.import_module("e2b_code_interpreter")
            api_key = os.getenv("E2B_API_KEY")
            return api_key is not None and api_key.strip() != ""
        except ImportError:
            return False
    
    @property
    def sandbox_type(self) -> str:
        return "e2b"
    
    async def start(self) -> None:
        """Start/initialize the sandbox environment."""
        if self._is_running:
            return
        
        if not self.is_available:
            raise RuntimeError(
                "E2B is not available. Please install e2b-code-interpreter and set E2B_API_KEY"
            )
        
        try:
            from e2b_code_interpreter import Sandbox
        except ImportError:
            raise ImportError(
                "e2b-code-interpreter not installed. "
                "Install with: pip install e2b-code-interpreter"
            )
        
        api_key = os.getenv("E2B_API_KEY")
        if not api_key:
            raise ValueError("E2B_API_KEY environment variable not set")
        
        # Create E2B sandbox (this starts a cloud VM)
        self._sandbox = await asyncio.to_thread(Sandbox.create, api_key=api_key)
        self._is_running = True
        logger.info("E2B sandbox initialized")
    
    async def stop(self) -> None:
        """Stop/cleanup the sandbox environment."""
        if not self._is_running:
            return
        
        if self._sandbox:
            try:
                await asyncio.to_thread(self._sandbox.kill)
            except Exception as e:
                logger.warning(f"Failed to kill E2B sandbox: {e}")
            self._sandbox = None
            self._contexts = {}
        
        self._is_running = False
        logger.info("E2B sandbox stopped")
    
    async def execute(
        self,
        code: str,
        language: str = "python",
        limits: Optional[ResourceLimits] = None,
        env: Optional[Dict[str, str]] = None,
        working_dir: Optional[str] = None,
    ) -> SandboxResult:
        """Execute code in the sandbox."""
        if not self._is_running:
            await self.start()
        
        limits = limits or self.config.resource_limits
        execution_id = str(uuid.uuid4())
        started_at = time.time()
        
        try:
            if language == "bash":
                result = await self._execute_bash_command(code, limits, env, working_dir)
            else:
                # Default to Python for other languages
                result = await self._execute_python_code(code, limits, env, working_dir)
            
            result.execution_id = execution_id
            result.started_at = started_at
            result.completed_at = time.time()
            result.duration_seconds = result.completed_at - started_at
            
            return result
            
        except Exception as e:
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.FAILED,
                error=str(e),
                duration_seconds=time.time() - started_at,
                started_at=started_at,
                completed_at=time.time(),
            )
    
    async def _keep_alive(self, limits: ResourceLimits) -> None:
        """Start the lifetime of the VM again, long enough for one command.

        E2B switches a VM off 300 s after its start, also while it is in use,
        unless the lifetime is set again.
        """
        try:
            await asyncio.to_thread(
                self._sandbox.set_timeout, max(300, limits.timeout_seconds + 60)
            )
        except Exception as e:
            logger.warning(f"Could not extend the lifetime of the E2B sandbox: {e}")
    
    async def _execute_python_code(
        self,
        code: str,
        limits: ResourceLimits,
        env: Optional[Dict[str, str]],
        working_dir: Optional[str] = None,
    ) -> SandboxResult:
        """Execute Python code using E2B code interpreter."""
        await self._keep_alive(limits)
        try:
            context = None
            if working_dir:
                # The code interpreter takes the directory from its context.
                # One context for each directory, so that variables survive
                # between calls as they do in the default context.
                context = self._contexts.get(working_dir)
                if context is None:
                    context = await asyncio.to_thread(
                        self._sandbox.create_code_context, cwd=working_dir
                    )
                    self._contexts[working_dir] = context

            # Run in executor to avoid blocking the event loop
            execution = await asyncio.to_thread(
                self._sandbox.run_code,
                code,
                context=context,
                envs=env,
                timeout=limits.timeout_seconds,
            )
            
            # Printed text comes in chunks that keep their own line ends. The
            # value of the last expression comes separately, in results.
            stdout = "".join(execution.logs.stdout)
            stderr = "".join(execution.logs.stderr)
            values = [str(r.text) for r in execution.results if r.text]
            if values:
                if stdout and not stdout.endswith("\n"):
                    stdout += "\n"
                stdout += "\n".join(values)
            
            if execution.error:
                if stderr and not stderr.endswith("\n"):
                    stderr += "\n"
                stderr += execution.error.traceback or str(execution.error)
                exit_code = 1
                status = SandboxStatus.FAILED
            else:
                exit_code = 0
                status = SandboxStatus.COMPLETED
            
            return SandboxResult(
                status=status,
                exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
            )
            
        except Exception as e:
            if "timeout" in str(e).lower():
                return SandboxResult(
                    status=SandboxStatus.TIMEOUT,
                    error=f"Execution timed out after {limits.timeout_seconds}s",
                )
            else:
                return SandboxResult(
                    status=SandboxStatus.FAILED,
                    error=str(e),
                )
    
    async def _execute_bash_command(
        self,
        command: str,
        limits: ResourceLimits,
        env: Optional[Dict[str, str]],
        working_dir: Optional[str],
    ) -> SandboxResult:
        """Execute bash command using E2B terminal."""
        await self._keep_alive(limits)
        try:
            # Every run() is a new shell, so the environment and the directory
            # have to travel with the command itself.
            result = await asyncio.to_thread(
                self._sandbox.commands.run,
                command,
                envs=env,
                cwd=working_dir,
                timeout=limits.timeout_seconds,
            )
            
            return SandboxResult(
                status=SandboxStatus.COMPLETED if result.exit_code == 0 else SandboxStatus.FAILED,
                exit_code=result.exit_code,
                stdout=result.stdout or "",
                stderr=result.stderr or "",
            )
            
        except Exception as e:
            # E2B raises for every command that ends with an error code. The
            # exception carries the result. Check this before the text: what
            # the command printed may contain the word "timeout".
            exit_code = getattr(e, "exit_code", None)
            if isinstance(exit_code, int):
                return SandboxResult(
                    status=SandboxStatus.FAILED,
                    exit_code=exit_code,
                    stdout=getattr(e, "stdout", None) or "",
                    stderr=getattr(e, "stderr", None) or "",
                )
            if "timeout" in str(e).lower():
                return SandboxResult(
                    status=SandboxStatus.TIMEOUT,
                    error=f"Command timed out after {limits.timeout_seconds}s",
                )
            else:
                return SandboxResult(
                    status=SandboxStatus.FAILED,
                    error=str(e),
                )
    
    async def execute_file(
        self,
        file_path: str,
        args: Optional[List[str]] = None,
        limits: Optional[ResourceLimits] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        """Execute a file in the sandbox."""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                code = f.read()
            
            from ._shell import is_shell_script

            # Everything that is not a shell file is run as Python
            language = "bash" if is_shell_script(file_path) else "python"
            if not args:
                return await self.execute(code, language=language, limits=limits, env=env)
            
            # Arguments need a real file in the sandbox
            remote_path = f"/tmp/{uuid.uuid4().hex}_{os.path.basename(file_path)}"
            if not await self.write_file(remote_path, code):
                return SandboxResult(
                    status=SandboxStatus.FAILED,
                    error=f"Could not upload {file_path} to sandbox",
                )
            interpreter = "bash" if language == "bash" else "python3"
            try:
                return await self.run_command(
                    [interpreter, remote_path, *args], limits=limits, env=env
                )
            finally:
                # Best effort: after a timeout the VM may be gone
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(self._sandbox.files.remove, remote_path)
                
        except FileNotFoundError:
            return SandboxResult(
                status=SandboxStatus.FAILED,
                error=f"File not found: {file_path}",
            )
        except Exception as e:
            return SandboxResult(
                status=SandboxStatus.FAILED,
                error=str(e),
            )
    
    async def run_command(
        self,
        command: Union[str, List[str]],
        limits: Optional[ResourceLimits] = None,
        env: Optional[Dict[str, str]] = None,
        working_dir: Optional[str] = None,
    ) -> SandboxResult:
        """Run a shell command in the sandbox."""
        if not self._is_running:
            await self.start()
        
        if isinstance(command, list):
            command = shlex.join(command)
        
        return await self._execute_bash_command(command, limits or self.config.resource_limits, env, working_dir)
    
    async def write_file(
        self,
        path: str,
        content: Union[str, bytes],
    ) -> bool:
        """Write a file to the sandbox."""
        if not self._is_running:
            await self.start()
        
        try:
            await asyncio.to_thread(self._sandbox.files.write, path, content)
            return True
        except Exception as e:
            logger.error(f"Failed to write file {path}: {e}")
            return False
    
    async def read_file(
        self,
        path: str,
    ) -> Optional[Union[str, bytes]]:
        """Read a file from the sandbox."""
        if not self._is_running:
            await self.start()
        
        try:
            data = bytes(
                await asyncio.to_thread(self._sandbox.files.read, path, format="bytes")
            )
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError:
                return data
        except Exception as e:
            logger.warning(f"Failed to read file {path}: {e}")
            return None
    
    async def list_files(
        self,
        path: str = "/",
    ) -> List[str]:
        """List files in a sandbox directory."""
        if not self._is_running:
            await self.start()
        
        try:
            # find ends with code 1 when it may not read one of the folders, but
            # still prints the rest, so the exit code is not checked.
            result = await self.run_command(["find", path, "-type", "f"])
            return [f for f in result.stdout.splitlines() if f.strip()]
        except Exception:
            return []
    
    def get_status(self) -> Dict[str, Any]:
        """Get sandbox status information."""
        return {
            "available": self.is_available,
            "type": self.sandbox_type,
            "running": self._is_running,
            "api_key_set": bool(os.getenv("E2B_API_KEY")),
        }
    
    async def cleanup(self) -> None:
        """Clean up sandbox resources."""
        if self._sandbox:
            try:
                # E2B sandbox cleanup is handled by the platform
                # We can optionally clear files or reset state here
                pass
            except Exception as e:
                logger.warning(f"Cleanup error: {e}")
    
    async def reset(self) -> None:
        """Reset sandbox to initial state."""
        await self.stop()
        await self.start()