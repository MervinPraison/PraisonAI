"""xAI Grok CLI backend."""

from __future__ import annotations

import asyncio
import copy
import os
import subprocess
import warnings
from typing import AsyncIterator, List, Optional

from ._errors import called_process_error_message
from ._process import communicate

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
    command="grok",
    args=["--always-approve", "--output-format", "plain"],
    output="text",
    input="single",
    timeout_ms=300_000,
)


class GrokBackend:
    """Grok CLI backend — delegates agent turns to ``grok --single``."""

    def __init__(self, config: Optional[CliBackendConfig] = None, unsafe: bool = False):
        """Initialize with custom or default configuration.

        Args:
            config: Custom configuration or None for defaults
            unsafe: With env PRAISONAI_GROK_BYPASS_PERMISSIONS=1, keep ``--always-approve``
                in the next release too, where the default arguments no longer have it
        """
        self.config = copy.deepcopy(config if config is not None else DEFAULT_CONFIG)
        self._approve_all = unsafe and os.getenv("PRAISONAI_GROK_BYPASS_PERMISSIONS") == "1"

    async def execute(
        self,
        prompt: str,
        *,
        session: Optional[CliSessionBinding] = None,
        images: Optional[List[str]] = None,
        system_prompt: Optional[str] = None,
        **kwargs,
    ) -> CliBackendResult:
        cmd = self._build_command(
            prompt,
            session=session,
            images=images,
            system_prompt=system_prompt,
            **kwargs,
        )
        try:
            content = await self._execute_subprocess(cmd)
            return CliBackendResult(
                content=content.strip(),
                session_id=session.session_id if session else None,
                metadata={"command": cmd},
            )
        except subprocess.CalledProcessError as exc:
            return CliBackendResult(
                content="",
                error=f"Grok CLI failed: {called_process_error_message(exc)}",
                metadata={"command": cmd, "return_code": getattr(exc, "returncode", -1)},
            )
        except TimeoutError as exc:
            return CliBackendResult(
                content="",
                error=f"Grok CLI failed: {exc}",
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
        **kwargs,
    ) -> List[str]:
        if not self._approve_all and self.config.args == DEFAULT_CONFIG.args:
            warnings.warn(
                "From the next release on, Grok asks before it runs a tool: --always-approve is no longer a default "
                "argument. To keep it, use GrokBackend(unsafe=True) with PRAISONAI_GROK_BYPASS_PERMISSIONS=1.",
                FutureWarning, stacklevel=3)
        cmd = [self.config.command, *self.config.args, "--cwd", kwargs.get("cwd") or os.getcwd()]

        model = kwargs.get("model")
        if model:
            cmd.extend(["--model", str(model)])

        if session and session.session_id and getattr(session, "is_resume", False):
            cmd.extend(["--resume", session.session_id])

        if system_prompt:
            cmd.extend(["--system-prompt-override", system_prompt])

        if images:
            for image_path in images:
                cmd.extend(["--image", image_path])

        cmd.extend(["-p", prompt])
        return cmd

    async def _execute_subprocess(self, cmd: List[str]) -> str:
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self._get_env(),
            start_new_session=True,
        )
        try:
            stdout, stderr = await communicate(process, timeout=self.config.timeout_ms / 1000)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"Grok CLI timed out after {self.config.timeout_ms}ms") from exc

        if process.returncode != 0:
            error_msg = stderr.decode() if stderr else f"Exit code {process.returncode}"
            raise subprocess.CalledProcessError(process.returncode, cmd, stderr=error_msg)

        return stdout.decode()

    def _get_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for var in self.config.clear_env:
            env.pop(var, None)
        env.update(self.config.env)
        return env
