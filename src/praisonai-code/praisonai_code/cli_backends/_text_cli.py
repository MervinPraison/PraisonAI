"""What the Codex, Gemini and Grok backends share: one command per turn, one answer back."""

from __future__ import annotations

import asyncio
import copy
import os
import subprocess
from typing import AsyncIterator, List, Optional, Tuple

from praisonaiagents.cli_backend.protocols import (
    CliBackendConfig,
    CliBackendDelta,
    CliBackendResult,
    CliSessionBinding,
)

from ._errors import called_process_error_message
from ._process import communicate
from ._sessions import ToolSessions, is_stale_session_error, reported_error

# Default of ``_build_command(_resume_id=...)``: look the id up. ``None`` means a new conversation.
_UNSET = object()


def clean_env(config: CliBackendConfig) -> dict[str, str]:
    """The environment of a CLI: ours without ``config.clear_env``, then ``config.env``."""
    env = dict(os.environ)
    for var in config.clear_env:
        env.pop(var, None)
    env.update(config.env)
    return env


class TextCliBackend:
    """A subclass sets the class attributes, builds the command and reads the reply."""

    tool: str  # the key of its stored sessions
    label: str  # as in "Codex CLI failed: ..."
    default_config: CliBackendConfig
    multi_modal = False  # True: images go out with the command
    runs_in_cwd = False  # True: the CLI has no folder option, so its process starts in ``cwd``

    def __init__(self, config: Optional[CliBackendConfig] = None):
        self.config = copy.deepcopy(config if config is not None else self.default_config)
        self._sessions = ToolSessions(self.tool)

    def capabilities(self):
        from praisonaiagents.runtime.capabilities import RuntimeCapabilityMatrix

        # stream() yields one final block, so streaming_deltas stays False.
        return RuntimeCapabilityMatrix(
            basic_chat=True, async_execution=True,
            multi_modal=self.multi_modal,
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
        run = {"cwd": kwargs.get("cwd")} if self.runs_in_cwd else {}
        try:
            content = await self._execute_subprocess(cmd, **run)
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
                error=f"{self.label} failed: {error_msg}",
                metadata={"command": cmd, "return_code": getattr(exc, "returncode", -1)},
            )
        except TimeoutError as exc:
            return CliBackendResult(
                content="",
                error=f"{self.label} failed: {exc}",
                metadata={"command": cmd, "timeout_ms": self.config.timeout_ms},
            )

    async def stream(self, prompt: str, **kwargs) -> AsyncIterator[CliBackendDelta]:
        result = await self.execute(prompt, **kwargs)
        if result.error:
            yield CliBackendDelta(type="error", content=result.error)
            return
        yield CliBackendDelta(type="text", content=result.content)

    def _build_command(self, prompt: str, **kwargs) -> List[str]:
        raise NotImplementedError

    @staticmethod
    def _read_reply(output: str) -> Tuple[str, Optional[str]]:
        """The answer and the tool's own session id."""
        raise NotImplementedError

    async def _execute_subprocess(self, cmd: List[str], cwd: Optional[str] = None) -> str:
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=(cwd or os.getcwd()) if self.runs_in_cwd else cwd,
            env=self._get_env(),
            start_new_session=True,
        )
        try:
            stdout, stderr = await communicate(process, timeout=self.config.timeout_ms / 1000)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"{self.label} timed out after {self.config.timeout_ms}ms") from exc

        if process.returncode != 0:
            error_msg = reported_error(stdout.decode()) or (
                stderr.decode() if stderr else f"Exit code {process.returncode}")
            raise subprocess.CalledProcessError(process.returncode, cmd, stderr=error_msg)

        return stdout.decode()

    def _get_env(self) -> dict[str, str]:
        return clean_env(self.config)
