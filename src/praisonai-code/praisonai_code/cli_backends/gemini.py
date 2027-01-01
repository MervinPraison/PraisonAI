"""Google Gemini CLI backend."""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import subprocess
from typing import AsyncIterator, List, Optional, Tuple

from ._errors import called_process_error_message
from ._process import communicate
from ._sessions import ToolSessions, is_stale_session_error, json_objects, reported_error, with_option

logger = logging.getLogger(__name__)
_UNSET = object()

try:
    from praisonaiagents import (
        CliBackendConfig,
        CliBackendDelta,
        CliBackendProtocol,
        CliBackendResult,
        CliSessionBinding,
    )
except ImportError:
    from praisonaiagents.cli_backend.protocols import (
        CliBackendConfig,
        CliBackendDelta,
        CliBackendProtocol,
        CliBackendResult,
        CliSessionBinding,
    )

DEFAULT_CONFIG = CliBackendConfig(
    command="gemini",
    args=["--output-format", "text"],  # Safe by default - no auto-approve
    output="text",
    input="single",
    timeout_ms=300_000,
)


class GeminiBackend:
    """Gemini CLI backend — delegates agent turns to ``gemini -p``."""

    def __init__(self, config: Optional[CliBackendConfig] = None, unsafe: bool = False):
        """Initialize with custom or default configuration.

        Args:
            config: Custom configuration or None for defaults
            unsafe: If True and env PRAISONAI_GEMINI_BYPASS_PERMISSIONS=1,
                auto-approve every tool call and skip folder trust
        """
        self.config = copy.deepcopy(config if config is not None else DEFAULT_CONFIG)
        self._sessions = ToolSessions("gemini")

        # Bypass requires both the explicit flag and the env opt-in
        if unsafe and os.getenv("PRAISONAI_GEMINI_BYPASS_PERMISSIONS") == "1":
            logger.warning("SECURITY WARNING: Gemini backend running with --yolo - all tool approvals disabled!")
            for flag in ("--yolo", "--skip-trust"):
                if flag not in self.config.args:
                    self.config.args.insert(0, flag)

    def capabilities(self):
        from praisonaiagents.runtime.capabilities import RuntimeCapabilityMatrix

        # stream() yields one final block, so streaming_deltas stays False.
        return RuntimeCapabilityMatrix(
            basic_chat=True, async_execution=True,
            session_persistence=self.config.session_mode != "none",
        )

    async def execute(
        self,
        prompt: str,
        *,
        session: Optional[CliSessionBinding] = None,
        images: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> CliBackendResult:
        resumed_id = self._sessions.to_resume(session)
        cmd = self._build_command(
            prompt,
            session=session,
            images=images,
            system_prompt=system_prompt,
            _resume_id=resumed_id,
            **kwargs,
        )
        try:
            content = await self._execute_subprocess(cmd, cwd=kwargs.get("cwd"))
            return CliBackendResult(
                content=self._sessions.remember(session, self._read_reply(content)),
                session_id=session.session_id if session else None,
                metadata={"command": cmd},
            )
        except subprocess.CalledProcessError as exc:
            error_msg = called_process_error_message(exc)
            if resumed_id and is_stale_session_error(error_msg, tool_id=resumed_id):
                self._sessions.forget(session, expected_id=resumed_id)
            return CliBackendResult(
                content="",
                error=f"Gemini CLI failed: {error_msg}",
                metadata={"command": cmd, "return_code": getattr(exc, "returncode", -1)},
            )
        except TimeoutError as exc:
            return CliBackendResult(
                content="",
                error=f"Gemini CLI failed: {exc}",
                metadata={"command": cmd, "timeout_ms": self.config.timeout_ms},
            )

    async def stream(self, prompt: str, **kwargs) -> AsyncIterator[CliBackendDelta]:
        result = await self.execute(prompt, **kwargs)
        if result.error:
            yield CliBackendDelta(type="error", content=result.error)
            return
        yield CliBackendDelta(type="text", content=result.content)

    def _build_command(
        self,
        prompt: str,
        *,
        session: Optional[CliSessionBinding] = None,
        images: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        _resume_id: object = _UNSET,
        **kwargs,
    ) -> List[str]:
        # Only the JSON output names the session.
        cmd = [self.config.command, *with_option(self.config.args, "--output-format", "json")]

        model = kwargs.get("model")
        if model:
            cmd.extend(["-m", str(model)])

        tool_id = self._sessions.to_resume(session) if _resume_id is _UNSET else _resume_id
        if tool_id:
            cmd.extend(["--resume", str(tool_id)])

        if system_prompt:
            prompt = f"{system_prompt}\n\n{prompt}"

        cmd.extend(["-p", prompt])
        return cmd

    @staticmethod
    def _read_reply(output: str) -> Tuple[str, Optional[str]]:
        """The answer and the session id of a JSON reply."""
        for reply in json_objects(output):
            if "response" in reply or "session_id" in reply:
                return reply.get("response") or "", reply.get("session_id")
        return output, None  # not the JSON reply: plain text

    async def _execute_subprocess(self, cmd: List[str], cwd: Optional[str] = None) -> str:
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd or os.getcwd(),
            env=self._get_env(),
            start_new_session=True,
        )
        try:
            stdout, stderr = await communicate(process, timeout=self.config.timeout_ms / 1000)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"Gemini CLI timed out after {self.config.timeout_ms}ms") from exc

        if process.returncode != 0:
            error_msg = reported_error(stdout.decode()) or (
                stderr.decode() if stderr else f"Exit code {process.returncode}")
            raise subprocess.CalledProcessError(process.returncode, cmd, stderr=error_msg)

        return stdout.decode()

    def _get_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for var in self.config.clear_env:
            env.pop(var, None)
        env.update(self.config.env)
        return env
