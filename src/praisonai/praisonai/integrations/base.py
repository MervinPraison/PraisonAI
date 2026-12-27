"""
Base class for external CLI tool integrations.

Provides a consistent interface for integrating with AI coding CLI tools
like Claude Code, Gemini CLI, Codex CLI, and Cursor CLI.

Features:
- Lazy availability checking with caching
- Async subprocess execution
- Tool wrapper for agent integration
- Timeout handling
"""

from abc import ABC, abstractmethod
from typing import AsyncIterator, Optional, Dict, Any, Tuple, List
import asyncio
import contextlib
import json
import shutil
import os
import threading
from praisonai._errors import _WrapperError
from praisonaiagents.utils.process import end_async_process, ends_with_program


class CLIExecutionError(_WrapperError, RuntimeError):
    """Raised when a CLI command fails with non-zero exit code."""
    
    def __init__(self, cmd: List[str], returncode: int, stderr: str):
        stderr_excerpt = stderr.strip()[:500] if stderr.strip() else "(no error message)"
        cmd_str = ' '.join(cmd) if cmd else "unknown command"
        hint = f"Hint: ensure the CLI is installed and authenticated; try '{cmd_str} --help' or rerun the command manually."
        super().__init__(f"{cmd[0]} exited {returncode}: {stderr_excerpt}. {hint}")
        self.cmd = cmd
        self.returncode = returncode
        self.stderr = stderr


class BaseCLIIntegration(ABC):
    """
    Abstract base class for external CLI tool integrations.
    
    Provides:
    - Lazy availability checking with class-level caching
    - Async subprocess execution with timeout handling
    - Tool wrapper for PraisonAI agent integration
    
    Subclasses must implement:
    - cli_command property: The CLI command name
    - execute method: Execute the CLI and return result
    - stream method: Stream output from the CLI
    
    Example:
        class MyIntegration(BaseCLIIntegration):
            @property
            def cli_command(self) -> str:
                return "my-cli"
            
            async def execute(self, prompt: str, **options) -> str:
                return await self.execute_async(["my-cli", "-p", prompt])
            
            async def stream(self, prompt: str, **options):
                async for line in self.stream_async(["my-cli", "-p", prompt]):
                    yield line
    """
    
    # Presentation metadata used by every surface that lists external agents
    # (``--external-agent`` choices, the UI settings toggles, install hints).
    # Third-party integrations may override these; sensible defaults are
    # derived from the registered name when they are left as None.
    display_label: Optional[str] = None
    install_hint: Optional[str] = None

    # Class-level cache for availability checks (shared across instances).
    # Access is guarded by _availability_cache_lock for thread-safety.
    _availability_cache: Dict[str, bool] = {}
    _availability_cache_lock = threading.Lock()

    def __init__(self, workspace: str = ".", timeout: int = 300):
        """
        Initialize the CLI integration.
        
        Args:
            workspace: Working directory for CLI execution (default: current dir)
            timeout: Default timeout in seconds for CLI execution (default: 300)
        """
        self.workspace = workspace
        self.timeout = timeout
    
    @property
    @abstractmethod
    def cli_command(self) -> str:
        """
        Return the CLI command name.
        
        This is used for availability checking and tool naming.
        
        Returns:
            str: The CLI command (e.g., "claude", "gemini", "codex", "cursor-agent")
        """
        pass
    
    @property
    def is_available(self) -> bool:
        """
        Check if the CLI tool is installed and available.
        
        Uses class-level caching (guarded by a lock) to avoid repeated
        filesystem checks across instances and threads.
        
        Returns:
            bool: True if the CLI is available, False otherwise
        """
        cmd = self.cli_command
        cache = BaseCLIIntegration._availability_cache
        with BaseCLIIntegration._availability_cache_lock:
            if cmd not in cache:
                cache[cmd] = shutil.which(cmd) is not None
            return cache[cmd]
    
    @classmethod
    def invalidate_availability(cls, command: Optional[str] = None) -> None:
        """
        Invalidate availability cache for CLI tools.
        
        Args:
            command: Specific CLI command to invalidate, or None to clear all
        """
        with cls._availability_cache_lock:
            if command is None:
                cls._availability_cache.clear()
            else:
                cls._availability_cache.pop(command, None)
    
    @abstractmethod
    async def execute(self, prompt: str, **options) -> str:
        """
        Execute the CLI tool and return the result.
        
        Args:
            prompt: The prompt/query to send to the CLI
            **options: Additional options for the CLI
            
        Returns:
            str: The CLI output
        """
        pass
    
    @abstractmethod
    async def stream(self, prompt: str, **options) -> AsyncIterator[Dict[str, Any]]:
        """
        Stream output from the CLI tool.
        
        Args:
            prompt: The prompt/query to send to the CLI
            **options: Additional options for the CLI
            
        Yields:
            dict: Parsed output events from the CLI
        """
        pass
    
    async def execute_async(self, cmd: List[str], timeout: Optional[int] = None) -> str:
        """
        Execute a command asynchronously and return stdout.
        
        Args:
            cmd: Command and arguments as a list
            timeout: Timeout in seconds (uses self.timeout if not specified)
            
        Returns:
            str: The command's stdout
            
        Raises:
            TimeoutError: If the command times out
            CLIExecutionError: If the command fails with non-zero exit code
        """
        return (await self._run_command(cmd, timeout))[0]
    
    async def execute_async_with_stderr(
        self, 
        cmd: List[str], 
        timeout: Optional[int] = None
    ) -> Tuple[str, str]:
        """
        Execute a command asynchronously and return both stdout and stderr.
        
        Args:
            cmd: Command and arguments as a list
            timeout: Timeout in seconds (uses self.timeout if not specified)
            
        Returns:
            Tuple[str, str]: (stdout, stderr)
            
        Raises:
            TimeoutError: If the command times out
        """
        return await self._run_command(cmd, timeout)
    
    async def _run_command(self, cmd: List[str], timeout: Optional[int]) -> Tuple[str, str]:
        """Run a command for both methods above, so a subclass can override either."""
        timeout = timeout or self.timeout
        
        # Own process group plus the shared guard, so the coding CLI and every
        # child it started end together on timeout, cancellation or program exit
        # — the same lifecycle the CLI backends use
        # (see ``praisonaiagents.utils.process``).
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.workspace,
            env=self.get_env(),
            start_new_session=True,
        )
        
        try:
            with ends_with_program(proc):
                try:
                    stdout, stderr = await asyncio.wait_for(
                        proc.communicate(),
                        timeout=timeout
                    )
                except asyncio.TimeoutError as e:
                    raise TimeoutError(
                        f"Command timed out after {timeout}s: {' '.join(cmd)}"
                    ) from e
        except BaseException:
            # Reap the child tree on any exit path — including caller
            # cancellation (CancelledError), which is not caught above — so a
            # cancelled request never leaks a running subprocess, its children
            # or its two pipes.
            await end_async_process(proc)
            raise
        
        # Check exit code and raise error if non-zero
        if proc.returncode != 0:
            raise CLIExecutionError(cmd, proc.returncode, stderr.decode(errors="replace"))
        
        return stdout.decode(errors="replace"), stderr.decode(errors="replace")
    
    async def stream_async(
        self, 
        cmd: List[str], 
        timeout: Optional[int] = None
    ) -> AsyncIterator[str]:
        """
        Stream stdout lines from a command asynchronously.
        
        Args:
            cmd: Command and arguments as a list
            timeout: Timeout in seconds for the entire operation
            
        Yields:
            str: Each line of output
            
        Raises:
            TimeoutError: If the stream exceeds the timeout budget
            CLIExecutionError: If the command fails with non-zero exit code
        """
        import time
        timeout = timeout or self.timeout
        # Deadline-based budget: applied to each stdout read and to the final
        # stderr/wait drain so a stalled subprocess cannot hang forever.
        deadline = (time.monotonic() + timeout) if timeout else None
        stderr_buffer = []
        stderr_task = None
        
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.workspace,
            env=self.get_env(),
            start_new_session=True,
        )
        
        def _remaining():
            """Remaining timeout budget in seconds, or None when unbounded."""
            if deadline is None:
                return None
            return max(0.0, deadline - time.monotonic())
        
        try:
            with ends_with_program(proc):
                async def read_stderr():
                    """Read stderr into buffer for error reporting"""
                    while True:
                        line = await proc.stderr.readline()
                        if not line:
                            break
                        stderr_buffer.append(line.decode(errors="replace").rstrip('\n'))
                
                # Start reading stderr in background
                stderr_task = asyncio.create_task(read_stderr())
                
                while True:
                    remaining = _remaining()
                    if remaining is not None and remaining <= 0:
                        raise asyncio.TimeoutError
                    line = await asyncio.wait_for(proc.stdout.readline(), timeout=remaining)
                    if not line:
                        break
                    yield line.decode(errors="replace").rstrip('\n')
                
                # Wait for stderr reading to complete and process to finish,
                # bounded by the remaining budget so drain cannot hang either.
                await asyncio.wait_for(stderr_task, timeout=_remaining())
                await asyncio.wait_for(proc.wait(), timeout=_remaining())
                
                # Check exit code and raise error if non-zero
                if proc.returncode != 0:
                    stderr_text = '\n'.join(stderr_buffer)
                    raise CLIExecutionError(cmd, proc.returncode, stderr_text)
                
        except asyncio.TimeoutError as e:
            raise TimeoutError(
                f"Stream timed out after {timeout}s: {' '.join(cmd)}"
            ) from e
        finally:
            if proc.returncode is None:
                # End the whole tree and close the pipes: a child that is still
                # running may hold them and keep ``wait()`` from returning.
                await end_async_process(proc)
            # Always finish the concurrent stderr reader so it cannot outlive this
            # generator as a pending task or surface an uncollected exception on
            # the caller's loop (e.g. when the timeout branch above bailed early).
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await stderr_task
    
    async def stream_json_events(self, cmd: List[str]) -> AsyncIterator[Dict[str, Any]]:
        """
        Stream the JSON lines a command prints.
        
        Args:
            cmd: Command and arguments as a list
            
        Yields:
            dict: Each parsed line; a line that is not JSON becomes a text event
        """
        # aclosing: a caller that stops early also ends the child process.
        async with contextlib.aclosing(self.stream_async(cmd)) as lines:
            async for line in lines:
                if line.strip():
                    try:
                        event = json.loads(line)
                        yield event
                    except json.JSONDecodeError:
                        yield {"type": "text", "content": line}
    
    def as_tool(self) -> callable:
        """
        Return a callable suitable for use as a PraisonAI agent tool.

        The returned function is synchronous but safe to call from *both* sync
        and async contexts. It routes through ``run_sync_or_offload`` so that an
        async agent runtime (which invokes tools from inside its event loop) no
        longer trips ``run_sync()``'s fail-loud guard.

        Prefer :meth:`as_async_tool` when registering with a native async agent
        to skip the worker-thread hop entirely.

        Returns:
            callable: A function that can be used as an agent tool
        """
        # Capture self for closure
        integration = self
        
        def tool_func(query: str) -> str:
            """Execute the CLI tool with the given query."""
            from .._async_bridge import run_sync_or_offload
            return run_sync_or_offload(integration.execute(query))
        
        # Set function metadata for agent tool registration
        tool_func.__name__ = f"{self.cli_command}_tool"
        tool_func.__doc__ = f"Execute {self.cli_command} for coding tasks."
        
        return tool_func

    def as_async_tool(self) -> callable:
        """
        Return a native async callable for use as a PraisonAI agent tool.

        Preferred inside async agent runtimes: it awaits ``execute`` directly on
        the running loop with no thread hop.

        Returns:
            callable: A coroutine function usable as an async agent tool
        """
        # Capture self for closure
        integration = self

        async def atool_func(query: str) -> str:
            """Execute the CLI tool with the given query (async)."""
            return await integration.execute(query)

        # Set function metadata for agent tool registration
        atool_func.__name__ = f"{self.cli_command}_atool"
        atool_func.__doc__ = f"Execute {self.cli_command} for coding tasks (async)."

        return atool_func
    
    def get_env(self) -> Dict[str, str]:
        """
        Get environment variables for CLI execution.
        
        Subclasses can override this to add tool-specific environment variables.
        
        Returns:
            dict: Environment variables to pass to the CLI
        """
        return dict(os.environ)


def get_available_integrations() -> Dict[str, bool]:
    """
    Get a dictionary of all integrations and their availability status.
    
    Backward compatibility wrapper. Use ExternalAgentRegistry for new code.
    
    Returns:
        dict: Mapping of integration name to availability (True/False)
    """
    # Import here to avoid circular imports
    try:
        from .registry import get_registry
        from .._async_bridge import run_sync_or_offload
        return run_sync_or_offload(get_registry().get_available())
    
    except ImportError:
        # Fallback to original implementation
        from .claude_code import ClaudeCodeIntegration
        from .gemini_cli import GeminiCLIIntegration
        from .codex_cli import CodexCLIIntegration
        from .cursor_cli import CursorCLIIntegration
        
        integrations = {
            'claude': ClaudeCodeIntegration(),
            'gemini': GeminiCLIIntegration(),
            'codex': CodexCLIIntegration(),
            'cursor': CursorCLIIntegration(),
        }
        
        return {name: integration.is_available for name, integration in integrations.items()}
