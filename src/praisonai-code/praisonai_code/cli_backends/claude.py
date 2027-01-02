"""Claude Code CLI Backend.

Implementation of CliBackendProtocol for Claude Code CLI following OpenClaw patterns:
- Default configuration mirroring OpenClaw's claude-backend.ts
- Subprocess execution with JSONL parsing
- Environment sanitization and session management
"""

import os
import json
import asyncio
import contextlib
import subprocess
import copy
import logging
from typing import Optional, List, Dict, Any, AsyncIterator

from ._process import communicate, end_async_process, ends_with_program, running
from ._sessions import FolderSessions

logger = logging.getLogger(__name__)

# One event is one line, with a whole message or tool result in it. asyncio allows 64 KB.
MAX_LINE_BYTES = 64 * 1024 * 1024
_STDERR_TAIL_MAX_BYTES = 100_000
# What the CLI says to ``--resume`` of a conversation that it no longer has.
_NO_CONVERSATION = "No conversation found with session ID"

try:
    from praisonaiagents import CliBackendProtocol, CliBackendConfig, CliSessionBinding, CliBackendResult, CliBackendDelta
except ImportError:
    # Fallback for testing or development
    from praisonaiagents.cli_backend.protocols import CliBackendProtocol, CliBackendConfig, CliSessionBinding, CliBackendResult, CliBackendDelta


# Default configuration matching OpenClaw's extensions/anthropic/cli-backend.ts
DEFAULT_CONFIG = CliBackendConfig(
    command="claude",
    args=[
        "-p", 
        "--output-format", "stream-json",
        "--include-partial-messages",
        "--verbose",
        "--setting-sources", "user",
        "--permission-mode", "default"  # Safe by default - no bypass
    ],
    resume_args=["-p", "--output-format", "stream-json", "--resume", "{session_id}"],
    output="jsonl",
    input="stdin",
    live_session="claude-stdio",
    model_arg="--model",
    model_aliases={
        "opus": "opus",
        "sonnet": "sonnet",
        "haiku": "haiku"
    },
    session_arg="--session-id",
    session_mode="always",
    session_id_fields=["session_id"],
    system_prompt_arg="--append-system-prompt",
    system_prompt_when="first",
    image_arg="--image",
    # Environment sanitization from OpenClaw cli-shared.ts
    clear_env=[
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL", 
        "ANTHROPIC_OAUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_EXPORTER_OTLP_HEADERS",
        "OTEL_RESOURCE_ATTRIBUTES",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "AWS_PROFILE",
        "AWS_REGION",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN"
    ],
    bundle_mcp=True,
    bundle_mcp_mode="claude-config-file",
    serialize=True,
    timeout_ms=300_000
)


async def _read_stderr_tail(stream: asyncio.StreamReader) -> bytearray:
    """Drain stderr without retaining more than the last diagnostic bytes."""
    tail = bytearray()
    while chunk := await stream.read(8192):
        tail.extend(chunk)
        del tail[:-_STDERR_TAIL_MAX_BYTES]
    return tail


class ClaudeCodeBackend:
    """Claude Code CLI backend implementation."""

    def capabilities(self):
        from praisonaiagents.runtime.capabilities import RuntimeCapabilityMatrix

        return RuntimeCapabilityMatrix(
            basic_chat=True, async_execution=True, streaming_deltas=True,
            multi_modal=bool(self.config.image_arg),
            session_persistence=self.config.session_mode != "none",
        )
    
    def __init__(self, config: Optional[CliBackendConfig] = None, unsafe: bool = False):
        """Initialize with custom or default configuration.
        
        Args:
            config: Custom configuration or None for defaults
            unsafe: If True and env PRAISONAI_CLAUDE_BYPASS_PERMISSIONS=1, bypass permissions
        """
        self.config = copy.deepcopy(config if config is not None else DEFAULT_CONFIG)
        
        # Check for explicit bypass permission (requires both flag and env)
        if unsafe and os.getenv("PRAISONAI_CLAUDE_BYPASS_PERMISSIONS") == "1":
            logger.warning("SECURITY WARNING: Claude backend running with bypassPermissions - all tool approvals disabled!")
            # Find and replace the permission mode arg
            for i, arg in enumerate(self.config.args):
                if arg == "--permission-mode":
                    if i + 1 < len(self.config.args):
                        self.config.args[i + 1] = "bypassPermissions"
                    break
        elif "--permission-mode" in self.config.args:
            # Ensure we're not bypassing by default
            idx = self.config.args.index("--permission-mode")
            if idx + 1 < len(self.config.args) and self.config.args[idx + 1] == "bypassPermissions":
                logger.info("Overriding unsafe bypassPermissions to default mode")
                self.config.args[idx + 1] = "default"
        # The ids that the CLI has a conversation under, so a restart resumes them.
        self._sessions = FolderSessions("claude-code")
    
    def _keep_session(self, session, cmd: List[str], cwd: Optional[str], failure: Optional[str] = None) -> None:
        """Keep the id after a turn that worked; drop one that the CLI no longer has."""
        session_id = session.session_id if session else None
        if not session_id or session_id not in cmd:
            return
        if failure is None:
            self._sessions.here(cwd).remember(session, ("", session_id))
        elif f"{_NO_CONVERSATION}: {session_id}" in failure:
            self._sessions.here(cwd).forget(session)
    
    async def execute(
        self,
        prompt: str,
        *,
        session: Optional[CliSessionBinding] = None,
        images: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> CliBackendResult:
        """Execute a single prompt via Claude CLI."""
        cmd = self._build_command(
            prompt, 
            session=session,
            images=images,
            system_prompt=system_prompt,
            **kwargs
        )
        
        try:
            # Use execute mode (not streaming)
            result = await self._execute_subprocess(
                cmd,
                stdin_data=prompt if self.config.input == "stdin" else None,
                cwd=kwargs.get("cwd"),
            )
            self._keep_session(session, cmd, kwargs.get("cwd"))
            
            # Parse result based on output format
            if self.config.output == "json":
                try:
                    data = json.loads(result)
                    content = data.get("result", data.get("content", result))
                except json.JSONDecodeError:
                    content = result
            elif self.config.output == "jsonl":
                content_parts = []
                for line in result.splitlines():
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        content_parts.append(line)
                        continue

                    value = event.get("content", event.get("data", ""))
                    if isinstance(value, dict):
                        value = value.get("text", "")
                    if value:
                        content_parts.append(str(value))

                content = "".join(content_parts) or result
            else:
                content = result
            
            return CliBackendResult(
                content=content,
                session_id=session.session_id if session else None,
                metadata={"command": cmd}
            )
            
        except subprocess.CalledProcessError as e:
            error_msg = str(e)
            if hasattr(e, 'stderr') and e.stderr:
                try:
                    error_msg = e.stderr.decode() if isinstance(e.stderr, bytes) else str(e.stderr)
                except AttributeError:
                    error_msg = str(e.stderr)
            self._keep_session(session, cmd, kwargs.get("cwd"), f"{error_msg}\n{e.output or ''}")
            return CliBackendResult(
                content="",
                error=f"Claude CLI failed: {error_msg}",
                metadata={"command": cmd, "return_code": getattr(e, 'returncode', -1)}
            )
        except TimeoutError as e:
            return CliBackendResult(
                content="",
                error=f"Claude CLI failed: {e}",
                metadata={"command": cmd, "timeout_ms": self.config.timeout_ms}
            )
    
    async def stream(self, prompt: str, **kwargs) -> AsyncIterator[CliBackendDelta]:
        """Stream response deltas from Claude CLI."""
        cmd = self._build_command(prompt, output_format="stream-json", **kwargs)
        process = errors = None
        guard = contextlib.ExitStack()
        finished = False
        missing = ""  # the line of the output that says the conversation is gone
        
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE if self.config.input == "stdin" else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=kwargs.get("cwd"),
                env=self._get_env(),
                start_new_session=True,
                limit=MAX_LINE_BYTES,
            )
            running.add(process)
            guard.enter_context(ends_with_program(process))
            # Read from the start: the CLI stops once the pipe is full.
            errors = asyncio.create_task(_read_stderr_tail(process.stderr))
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.config.timeout_ms / 1000
            
            # Send prompt to stdin if needed
            if self.config.input == "stdin" and process.stdin is not None:
                # A CLI that ended without reading it says why in its output.
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    process.stdin.write(prompt.encode())
                    await asyncio.wait_for(process.stdin.drain(), deadline - loop.time())
                process.stdin.close()
            
            async for line in self._read_lines(process.stdout, deadline):
                if _NO_CONVERSATION in line:
                    missing = line
                if line.strip():
                    try:
                        event = json.loads(line)
                        delta_type = event.get("type", "text")
                        content = event.get("content", event.get("data", ""))
                        
                        yield CliBackendDelta(
                            type=delta_type,
                            content=str(content),
                            metadata=event
                        )
                    except json.JSONDecodeError:
                        # Fallback for non-JSON lines
                        yield CliBackendDelta(
                            type="text",
                            content=line,
                            metadata={}
                        )
            
            # Wait for process completion with timeout
            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)  # Short final wait
            except asyncio.TimeoutError:
                await end_async_process(process)
                
            if process.returncode != 0:
                # A child that is still running may hold it
                stderr = await asyncio.wait_for(errors, deadline - loop.time())
                error_msg = stderr.decode(errors="replace") if stderr else f"Process exited {process.returncode}"
                self._keep_session(kwargs.get("session"), cmd, kwargs.get("cwd"), f"{error_msg}\n{missing}")
                yield CliBackendDelta(
                    type="error",
                    content=f"Claude CLI error: {error_msg}",
                    metadata={"return_code": process.returncode}
                )
            else:
                self._keep_session(kwargs.get("session"), cmd, kwargs.get("cwd"))
            finished = True
                
        except asyncio.TimeoutError:
            if process:
                await end_async_process(process)
            yield CliBackendDelta(
                type="error",
                content=f"Claude CLI streaming timed out after {self.config.timeout_ms}ms",
                metadata={"command": cmd, "timeout": self.config.timeout_ms}
            )
                
        except Exception as e:
            yield CliBackendDelta(
                type="error",
                content=f"Stream error: {str(e)}",
                metadata={"command": cmd}
            )
        
        finally:
            # An error, a cancellation, or a caller that stopped reading. The CLI may
            # have ended by itself, with a child that still holds its output.
            try:
                guard.close()
                if errors is not None:
                    errors.cancel()
                    await asyncio.gather(errors, return_exceptions=True)
            finally:
                if process and not finished:
                    await end_async_process(process)
    
    def _build_command(
        self,
        prompt: str,
        *,
        session: Optional[CliSessionBinding] = None,
        images: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        output_format: Optional[str] = None,
        model: Optional[str] = None,
        **kwargs
    ) -> List[str]:
        """Build Claude CLI command with arguments."""
        # Start with base command and args
        cmd = [self.config.command] + list(self.config.args)
        
        # Override output format if specified
        if output_format:
            # Replace existing output format
            try:
                idx = cmd.index("--output-format")
                cmd[idx + 1] = output_format
            except ValueError:
                cmd.extend(["--output-format", output_format])
        
        # Add session if provided
        resume = bool(session and getattr(session, "is_resume", False))
        if session and session.session_id and self.config.session_mode != "none":
            # ``is_resume`` only knows the turns of this process.
            sessions = self._sessions.here(kwargs.get("cwd"))
            if resume:
                resume = not sessions.was_forgotten(session)
            elif self.config.resume_args:
                resume = sessions.lookup(session) is not None
            # Check if this is a resume scenario
            if resume and self.config.resume_args:
                # Use resume args and substitute session_id placeholder
                resume_cmd = []
                for arg in self.config.resume_args:
                    if arg == "{session_id}":
                        resume_cmd.append(session.session_id)
                    else:
                        resume_cmd.append(arg)
                cmd.extend(resume_cmd)
            elif self.config.session_arg:
                cmd.extend([self.config.session_arg, session.session_id])
        
        # Add model if specified
        if model and self.config.model_arg:
            # Prefer exact configured aliases before removing the provider prefix.
            bare_model = model.removeprefix("anthropic/")
            aliases = self.config.model_aliases
            resolved_model = aliases.get(model, aliases.get(bare_model, bare_model))
            cmd.extend([self.config.model_arg, resolved_model])
        
        # Add system prompt if specified and configured
        if system_prompt and self.config.system_prompt_arg:
            # Honor system_prompt_when setting
            should_add_system_prompt = True
            if self.config.system_prompt_when == "first":
                # Only add system prompt on first turn (not resume)
                should_add_system_prompt = not resume
            
            if should_add_system_prompt:
                cmd.extend([self.config.system_prompt_arg, system_prompt])
        
        # Add images if provided
        if images and self.config.image_arg:
            for image_path in images:
                cmd.extend([self.config.image_arg, image_path])
        
        # Add prompt as argument or prepare for stdin
        if self.config.input == "arg":
            cmd.append(prompt)
        
        return cmd
    
    async def _execute_subprocess(self, cmd: List[str], stdin_data: Optional[str] = None,
                                  cwd: Optional[str] = None) -> str:
        """Execute subprocess and return stdout."""
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if stdin_data is not None else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env=self._get_env(),
            start_new_session=True,
        )
        
        try:
            stdout, stderr = await communicate(
                process,
                stdin_data.encode() if stdin_data is not None else None,
                timeout=self.config.timeout_ms / 1000,
            )
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"Claude CLI timed out after {self.config.timeout_ms}ms") from exc
        
        if process.returncode != 0:
            error_msg = stderr.decode() if stderr else f"Exit code {process.returncode}"
            raise subprocess.CalledProcessError(
                process.returncode, cmd, output=stdout.decode(errors="replace"), stderr=error_msg)
        
        return stdout.decode()
    
    async def _read_lines(self, stream, deadline: float) -> AsyncIterator[str]:
        """Read lines from async stream, until ``deadline`` on the loop's clock."""
        loop = asyncio.get_running_loop()
        while True:
            line = await asyncio.wait_for(stream.readline(), deadline - loop.time())
            if not line:
                break
            yield line.decode().rstrip('\n')
    
    def _get_env(self) -> Dict[str, str]:
        """Get environment with sanitization."""
        env = dict(os.environ)
        
        # Clear specified environment variables
        for var in self.config.clear_env:
            env.pop(var, None)
        
        # Add custom environment variables
        env.update(self.config.env)
        
        return env
