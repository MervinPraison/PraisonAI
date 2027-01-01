"""
SSH Sandbox implementation for PraisonAI.

Provides remote code execution via SSH connections.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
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


class _CommandTimeoutError(asyncio.TimeoutError):
    """Raised only when a command hits its configured execution timeout."""


class SSHSandbox:
    """SSH-based sandbox for remote code execution.
    
    Executes code on remote servers via SSH connections with resource limits
    and security policies.
    
    Example:
        from praisonai_sandbox import SSHSandbox
        
        sandbox = SSHSandbox(
            host="gpu-server.example.com",
            user="ubuntu",
            key_file="~/.ssh/id_rsa",
        )
        result = await sandbox.execute("python train.py")
        print(result.stdout)
    
    Requires: asyncssh package (install with pip install praisonai[ssh])
    """
    
    def __init__(
        self,
        host: str,
        user: str = "root",
        port: int = 22,
        key_file: Optional[str] = None,
        password: Optional[str] = None,
        working_dir: str = "/tmp/praisonai",
        timeout: int = 300,
        config: Optional[SandboxConfig] = None,
    ):
        """Initialize the SSH sandbox.
        
        Args:
            host: Remote host to connect to
            user: SSH username
            port: SSH port
            key_file: Path to private key file
            password: SSH password (if not using key)
            working_dir: Working directory on remote host
            timeout: Connection timeout in seconds
            config: Only its security policy is read: nothing on the remote host
                applies it, so a policy with limits is refused here
        """
        from ._enforce import require_remote_enforceable

        require_remote_enforceable("SSHSandbox", config)
        self.host = host
        self.user = user
        self.port = port
        self.key_file = os.path.expanduser(key_file) if key_file else None
        self.password = password
        self.working_dir = working_dir
        self.timeout = timeout
        
        self._connection = None
        self._is_running = False
    
    @property
    def is_available(self) -> bool:
        """Check if SSH backend is available."""
        try:
            import asyncssh
            return True
        except ImportError:
            return False
    
    @property
    def sandbox_type(self) -> str:
        return "ssh"
    
    async def start(self) -> None:
        """Start/initialize the SSH connection."""
        if self._is_running:
            return
        
        if not self.is_available:
            raise RuntimeError(
                "SSH backend not available. Install with: pip install praisonai[ssh]"
            )
        
        try:
            import asyncssh
            
            # Prepare connection kwargs
            connect_kwargs = {
                "host": self.host,
                "port": self.port,
                "username": self.user,
                "connect_timeout": self.timeout,
            }
            
            if self.key_file:
                connect_kwargs["client_keys"] = [self.key_file]
            elif self.password:
                connect_kwargs["password"] = self.password
            else:
                # Try default key files
                connect_kwargs["client_keys"] = ["~/.ssh/id_rsa", "~/.ssh/id_ed25519"]
            
            self._connection = await asyncssh.connect(**connect_kwargs)
            
            # Create working directory
            await self._connection.run(f"mkdir -p {shlex.quote(self.working_dir)}")
            
            self._is_running = True
            logger.info(f"SSH sandbox connected to {self.user}@{self.host}:{self.port}")
            
        except Exception as e:
            raise RuntimeError(f"Failed to connect via SSH: {e}")
    
    async def stop(self) -> None:
        """Stop/cleanup the SSH connection."""
        if self._connection:
            self._connection.close()
            await self._connection.wait_closed()
            self._connection = None
        
        self._is_running = False
        logger.info(f"SSH sandbox disconnected from {self.host}")
    
    async def execute(
        self,
        code: str,
        language: str = "python",
        limits: Optional[ResourceLimits] = None,
        env: Optional[Dict[str, str]] = None,
        working_dir: Optional[str] = None,
    ) -> SandboxResult:
        """Execute code on the remote server.
        
        Args:
            code: Code to execute
            language: Programming language (python, bash, etc.)
            limits: Resource limits for execution
            env: Environment variables
            working_dir: Working directory for execution
            
        Returns:
            Execution result
        """
        if not self._is_running:
            await self.start()
        
        execution_id = str(uuid.uuid4())
        started_at = time.time()
        
        # Create temporary file for code
        remote_file = f"{self.working_dir}/exec_{execution_id}.{self._get_file_extension(language)}"
        
        try:
            # Write code to remote file
            await self.write_file(remote_file, code)
            
            # Build command
            command = self._build_command(language, remote_file, limits, env)
            
            # Execute command
            result = await self._run_command_with_limits(
                command, 
                limits, 
                working_dir or self.working_dir
            )
            
            completed_at = time.time()
            duration = completed_at - started_at
            
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.COMPLETED if result.exit_status == 0 else SandboxStatus.FAILED,
                exit_code=result.exit_status,
                stdout=result.stdout,
                stderr=result.stderr,
                duration_seconds=duration,
                started_at=started_at,
                completed_at=completed_at,
                metadata={"host": self.host, "language": language}
            )
            
        except _CommandTimeoutError:
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.TIMEOUT,
                error="Execution timed out",
                started_at=started_at,
                completed_at=time.time(),
                duration_seconds=time.time() - started_at,
                metadata={"host": self.host, "language": language}
            )
        except Exception as e:
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.FAILED,
                error=str(e),
                started_at=started_at,
                completed_at=time.time(),
                duration_seconds=time.time() - started_at,
                metadata={"host": self.host, "language": language}
            )
        finally:
            # Always cleanup temp file, never mask the real result/error with cleanup failure
            try:
                await self._connection.run(f"rm -f {shlex.quote(remote_file)}")
            except Exception:
                pass  # Don't propagate cleanup errors
    
    async def execute_file(
        self,
        file_path: str,
        args: Optional[List[str]] = None,
        limits: Optional[ResourceLimits] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> SandboxResult:
        """Execute a file on the remote server."""
        if not self._is_running:
            await self.start()
        
        execution_id = str(uuid.uuid4())
        started_at = time.time()
        
        try:
            # Build command
            command_parts = [shlex.quote(file_path)]
            if args:
                command_parts.extend(shlex.quote(arg) for arg in args)
            command = " ".join(command_parts)
            
            # Execute command
            result = await self._run_command_with_limits(command, limits, self.working_dir, env)
            
            completed_at = time.time()
            duration = completed_at - started_at
            
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.COMPLETED if result.exit_status == 0 else SandboxStatus.FAILED,
                exit_code=result.exit_status,
                stdout=result.stdout,
                stderr=result.stderr,
                duration_seconds=duration,
                started_at=started_at,
                completed_at=completed_at,
                metadata={"host": self.host, "file": file_path}
            )
            
        except _CommandTimeoutError as e:
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.TIMEOUT,
                error=str(e),
                started_at=started_at,
                completed_at=time.time(),
                duration_seconds=time.time() - started_at,
                metadata={"host": self.host, "file": file_path}
            )
        except Exception as e:
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.FAILED,
                error=str(e),
                started_at=started_at,
                completed_at=time.time(),
                duration_seconds=time.time() - started_at,
                metadata={"host": self.host, "file": file_path}
            )
    
    async def run_command(
        self,
        command: Union[str, List[str]],
        limits: Optional[ResourceLimits] = None,
        env: Optional[Dict[str, str]] = None,
        working_dir: Optional[str] = None,
        shell: bool = False,
    ) -> SandboxResult:
        """Run a command on the remote server.
        
        Args:
            command: String command or list of arguments
            limits: Resource limits to apply
            env: Environment variables
            working_dir: Working directory
            shell: If True, explicitly use shell. If False (default), execute safely without shell.
        """
        if not self._is_running:
            await self.start()
        
        execution_id = str(uuid.uuid4())
        started_at = time.time()
        
        try:
            # Convert command to string safely based on shell parameter
            if isinstance(command, list):
                if shell:
                    # Shell mode: join with proper quoting
                    command_str = " ".join(shlex.quote(arg) for arg in command)
                else:
                    # Non-shell mode: use shlex.join for proper escaping
                    command_str = shlex.join(command)
            else:
                # String command
                if not shell:
                    # Parse then re-join to ensure safe execution
                    try:
                        parts = shlex.split(command)
                        command_str = shlex.join(parts)
                    except ValueError:
                        # If parsing fails, quote the whole thing
                        command_str = shlex.quote(command)
                else:
                    # Shell mode: use as-is (caller explicitly opted in)
                    command_str = command
            
            # Execute command
            result = await self._run_command_with_limits(
                command_str, 
                limits, 
                working_dir or self.working_dir,
                env,
            )
            
            completed_at = time.time()
            duration = completed_at - started_at
            
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.COMPLETED if result.exit_status == 0 else SandboxStatus.FAILED,
                exit_code=result.exit_status,
                stdout=result.stdout,
                stderr=result.stderr,
                duration_seconds=duration,
                started_at=started_at,
                completed_at=completed_at,
                metadata={"host": self.host, "command": command}
            )
            
        except _CommandTimeoutError as e:
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.TIMEOUT,
                error=str(e),
                started_at=started_at,
                completed_at=time.time(),
                duration_seconds=time.time() - started_at,
                metadata={"host": self.host, "command": command}
            )
        except Exception as e:
            return SandboxResult(
                execution_id=execution_id,
                status=SandboxStatus.FAILED,
                error=str(e),
                started_at=started_at,
                completed_at=time.time(),
                duration_seconds=time.time() - started_at,
                metadata={"host": self.host, "command": command}
            )
    
    async def write_file(
        self,
        path: str,
        content: Union[str, bytes],
    ) -> bool:
        """Write a file to the remote server."""
        if not self._is_running:
            await self.start()
        
        try:
            # Create directory if needed
            directory = os.path.dirname(path)
            if directory:
                await self._connection.run(f"mkdir -p {shlex.quote(directory)}")
            
            # Write content
            async with self._connection.start_sftp_client() as sftp:
                if isinstance(content, str):
                    content = content.encode('utf-8')
                
                async with sftp.open(path, 'wb') as f:
                    await f.write(content)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to write file {path}: {e}")
            return False
    
    async def read_file(
        self,
        path: str,
    ) -> Optional[Union[str, bytes]]:
        """Read a file from the remote server."""
        if not self._is_running:
            await self.start()
        
        try:
            async with self._connection.start_sftp_client() as sftp:
                async with sftp.open(path, 'rb') as f:
                    content = await f.read()
                    
                # Try to decode as UTF-8, return bytes if it fails
                try:
                    return content.decode('utf-8')
                except UnicodeDecodeError:
                    return content
            
        except Exception as e:
            logger.error(f"Failed to read file {path}: {e}")
            return None
    
    async def list_files(
        self,
        path: str = "/",
    ) -> List[str]:
        """List files in a remote directory."""
        if not self._is_running:
            await self.start()
        
        try:
            # find ends with code 1 when it cannot read a subfolder, while still
            # printing the rest, so the exit status is not checked.
            result = await self._connection.run(f"find {shlex.quote(path)} -type f")
            return [line for line in (result.stdout or "").split("\n") if line.strip()]
            
        except Exception as e:
            logger.error(f"Failed to list files in {path}: {e}")
            return []
    
    def get_status(self) -> Dict[str, Any]:
        """Get SSH sandbox status information."""
        return {
            "available": self.is_available,
            "type": self.sandbox_type,
            "running": self._is_running,
            "host": self.host,
            "user": self.user,
            "port": self.port,
            "working_dir": self.working_dir,
        }
    
    async def cleanup(self) -> None:
        """Clean up remote sandbox resources."""
        if not self._is_running:
            return
        
        try:
            # Clean working directory
            await self._connection.run(f"rm -rf {shlex.quote(self.working_dir)}/*")
        except Exception as e:
            logger.warning(f"Failed to cleanup working directory: {e}")
    
    async def reset(self) -> None:
        """Reset sandbox to initial state."""
        await self.cleanup()
        if self._is_running:
            # Recreate working directory
            await self._connection.run(f"mkdir -p {shlex.quote(self.working_dir)}")
    
    def _get_file_extension(self, language: str) -> str:
        """Get file extension for language."""
        extensions = {
            "python": "py",
            "bash": "sh", 
            "shell": "sh",
            "javascript": "js",
            "typescript": "ts",
            "java": "java",
            "cpp": "cpp",
            "c": "c",
            "go": "go",
            "rust": "rs",
        }
        return extensions.get(language.lower(), "txt")
    
    _TIMEOUT_CMD = '"$(PATH=/usr/bin:/bin${PATH:+:$PATH}; command -v timeout || printf timeout)"'

    @staticmethod
    def _env_prefix(env: Optional[Dict[str, str]]) -> str:
        """``/usr/bin/env A=1 B=2 `` to put in front of a command, or nothing."""
        if not env:
            return ""
        for key in env:
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*\Z", key):
                raise ValueError(f"Invalid environment variable name: {key}")
        return "/usr/bin/env " + "".join(f"{key}={shlex.quote(value)} " for key, value in env.items())

    def _build_command(
        self, 
        language: str, 
        file_path: str, 
        limits: Optional[ResourceLimits],
        env: Optional[Dict[str, str]]
    ) -> str:
        """Build execution command for language."""
        java_command = None
        if language.lower() == "java":
            java_class_name = os.path.splitext(os.path.basename(file_path))[0]
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", java_class_name):
                raise ValueError(f"Invalid Java class name derived from file path: {java_class_name}")
            java_command = f"javac {shlex.quote(file_path)} && java {shlex.quote(java_class_name)}"

        interpreters = {
            "python": f"python3 {shlex.quote(file_path)}",
            "bash": f"bash {shlex.quote(file_path)}",
            "shell": f"bash {shlex.quote(file_path)}",
            "javascript": f"node {shlex.quote(file_path)}",
            "typescript": f"npx ts-node {shlex.quote(file_path)}",
        }

        if java_command:
            interpreters["java"] = java_command
        
        base_command = interpreters.get(language.lower(), f"cat {shlex.quote(file_path)}")
        
        # Add environment variables
        base_command = self._env_prefix(env) + base_command
        
        # Add resource limits using timeout and ulimit
        if limits:
            if limits.timeout_seconds > 0:
                base_command = f"{self._TIMEOUT_CMD} {limits.timeout_seconds} {base_command}"
            
            if limits.memory_mb > 0:
                # ulimit -v sets virtual memory limit in KB
                memory_kb = limits.memory_mb * 1024
                base_command = f"ulimit -v {memory_kb} && {base_command}"
        
        return base_command
    
    async def _run_command_with_limits(
        self,
        command: str,
        limits: Optional[ResourceLimits],
        working_dir: str,
        env: Optional[Dict[str, str]] = None,
    ):
        """Run command with resource limits.

        Raises:
            asyncio.TimeoutError: The command reached ``limits.timeout_seconds``.
        """
        # Change to working directory and execute command
        # Note: The command has already been processed for shell safety by the caller
        
        # Set timeout
        timeout = None
        if limits and limits.timeout_seconds > 0:
            timeout = limits.timeout_seconds
        
        # Build command with remote-side timeout if needed
        if timeout:
            # Use timeout command to ensure remote process terminates
            # The variables come after ``timeout``, so a PATH among them does not hide it.
            shell = f"{self._env_prefix(env)}/bin/sh"
            timeout_cmd = f"{self._TIMEOUT_CMD} {int(timeout)} {shell} -c {shlex.quote(command)}"
            full_command = f"cd {shlex.quote(working_dir)} && {timeout_cmd}"
        elif env:
            # The command can be several, as in "a && b", so a shell of its own gets
            # the variables.
            full_command = (
                f"cd {shlex.quote(working_dir)} && {self._env_prefix(env)}/bin/sh -c {shlex.quote(command)}"
            )
        else:
            full_command = f"cd {shlex.quote(working_dir)} && {command}"
        
        # Execute with timeout. Use asyncio.wait on a task so an inner SSH
        # connect/socket asyncio.TimeoutError stays distinct from our deadline.
        if timeout:
            started = time.monotonic()
            task = asyncio.ensure_future(self._connection.run(full_command))
            try:
                _, pending = await asyncio.wait({task}, timeout=timeout)
            except asyncio.CancelledError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
                raise
            if pending:
                task.cancel()
                task.add_done_callback(lambda t: None if t.cancelled() else t.exception())
                await asyncio.wait({task})
                if not task.cancelled():
                    task.exception()
                raise _CommandTimeoutError(f"Command timed out after {timeout}s")
            result = task.result()
            # The remote ``timeout`` program can be first. Its code is 124.
            if result.exit_status == 124 and time.monotonic() - started >= int(timeout):
                raise _CommandTimeoutError(f"Command timed out after {timeout}s")
        else:
            result = await self._connection.run(full_command)
        
        return result
