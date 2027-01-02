"""AtomCode CLI backend."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import subprocess
from typing import AsyncIterator, Dict, List, Optional

from praisonaiagents.cli_backend.protocols import (
    CliBackendConfig,
    CliBackendDelta,
    CliBackendResult,
    CliSessionBinding,
)

from ._errors import called_process_error_message
from ._process import communicate
from ._sessions import FolderSessions, is_stale_session_error

logger = logging.getLogger(__name__)

# Safe by default: ``atomcode -p`` runs shell commands without asking, and only ``--no-tools`` turns that off.
DEFAULT_CONFIG = CliBackendConfig(
    command="atomcode", args=["--output-format", "jsonl", "--no-tools"], output="jsonl")
_PROMPT_OPTIONS = ("-p", "--prompt", "--system-prompt", "--append-system-prompt")
# AtomCode words its errors in the language of the user; this is the Chinese for "no session matches".
_NO_SESSION_ZH = "任何项目里都没有"


class AtomCodeBackend:
    """Delegate turns to AtomCode and resume logical sessions, also after a restart."""

    def __init__(self, config: Optional[CliBackendConfig] = None, unsafe: bool = False):
        """Initialize with custom or default configuration.

        Args:
            config: Custom configuration or None for defaults
            unsafe: If True and env PRAISONAI_ATOMCODE_BYPASS_PERMISSIONS=1, give AtomCode its tools.
                It then runs shell commands without asking, and refuses other calls that need approval
        """
        self.config = copy.deepcopy(config if config is not None else DEFAULT_CONFIG)
        self._allow_tools = unsafe and os.getenv("PRAISONAI_ATOMCODE_BYPASS_PERMISSIONS") == "1"
        if self._allow_tools:
            logger.warning("SECURITY WARNING: AtomCode backend running with tools - shell commands are not approved!")
            self.config.args = [arg for arg in self.config.args if arg != "--no-tools"]
        # Remember the native ID for whichever session ID the caller receives. AtomCode goes back to
        # the folder of a session that it resumes, so each folder has its own.
        self._sessions = FolderSessions("atomcode")

    def capabilities(self):
        from praisonaiagents.runtime.capabilities import RuntimeCapabilityMatrix

        return RuntimeCapabilityMatrix(
            basic_chat=True, async_execution=True, multi_modal=True, session_persistence=False)

    async def execute(self, prompt: str, *, session: Optional[CliSessionBinding] = None, **kwargs) -> CliBackendResult:
        session_id = session.session_id if session else None
        sessions = self._sessions.here(kwargs.get("cwd"))
        resume_id = sessions.lookup(session)
        if resume_id is None and session is not None and session.is_resume and not (
                session_id and sessions.was_forgotten(session)):
            return CliBackendResult(
                content="", error="AtomCode has no session to resume under this id in this folder.")

        cmd = self._build_command(prompt, resume_id, **kwargs)
        failure = None
        try:
            stdout = await self._execute_subprocess(cmd, cwd=kwargs.get("cwd"))
        except subprocess.CalledProcessError as exc:
            stdout, failure = exc.output or "", exc
        except TimeoutError as exc:
            return CliBackendResult(content="", error=f"AtomCode CLI failed: {exc}",
                                    metadata={"command": self._shown(cmd), "timeout_ms": self.config.timeout_ms})
        content, native_id, error, stop_reason = self._parse(stdout)
        # A refusal can exit with 2 and still finish, but an explicit failure event takes precedence.
        if error or stop_reason != "Stopped" or (failure and failure.returncode != 2):
            if not error and failure and stop_reason in (None, "Stopped"):
                error = called_process_error_message(failure)
            error = error or f"stop reason {stop_reason}"  # stderr only has hints then
            if resume_id and (is_stale_session_error(error, tool_id=resume_id) or _NO_SESSION_ZH in error):
                sessions.forget(session, expected_id=resume_id)
            return CliBackendResult(
                content="", error=f"AtomCode CLI failed: {error}",
                metadata={"command": self._shown(cmd), "return_code": failure.returncode if failure else 0})
        if native_id:
            sessions.remember(CliSessionBinding(session_id=session_id or native_id), (content, native_id))
        return CliBackendResult(content=content, session_id=session_id or native_id,
                                metadata={"command": self._shown(cmd)})

    async def stream(self, prompt: str, **kwargs) -> AsyncIterator[CliBackendDelta]:
        result = await self.execute(prompt, **kwargs)
        yield CliBackendDelta(type="error" if result.error else "text", content=result.error or result.content)

    def _build_command(self, prompt: str, resume_id: Optional[str] = None, /, *,
                       images: Optional[List[str]] = None, system_prompt: Optional[str] = None, **kwargs) -> List[str]:
        cmd = [self.config.command, *self.config.args]
        if not self._allow_tools and "--no-tools" not in cmd:
            cmd.append("--no-tools")  # a config or a registry override may have replaced the default arguments
        if kwargs.get("model"):
            cmd.append(f"--model={kwargs['model']}")
        if resume_id is not None:
            cmd.append(f"--resume={resume_id}")
        if system_prompt:
            cmd.append(f"--append-system-prompt={system_prompt}")
        cmd.extend(f"--image={image}" for image in images or [])
        # ``=`` keeps a prompt that starts with a dash from being read as an option.
        return [*cmd, f"--prompt={prompt}"]

    @staticmethod
    def _shown(cmd: List[str]) -> List[str]:
        """The command for results and errors; hooks only mask a prompt that is an argument of its own."""
        shown: List[str] = []
        for arg in cmd:
            option, equals, _ = arg.partition("=")
            if shown and shown[-1] in _PROMPT_OPTIONS:
                arg = "<redacted>"
            elif equals and option in _PROMPT_OPTIONS:
                arg = f"{option}=<redacted>"
            shown.append(arg)
        return shown

    @staticmethod
    def _parse(stdout: str) -> tuple[str, Optional[str], str, Optional[str]]:
        """Return the last message, AtomCode's session id, the last error and why the turn ended."""
        messages, session_id, error, stop_reason = [""], None, "", None
        for line in stdout.split("\n"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            kind = event.get("type") if isinstance(event, dict) else None
            if kind == "run.started":
                observed_id = event.get("session_id")
                if isinstance(observed_id, str) and observed_id:
                    session_id = observed_id
            elif kind == "message.delta":
                text = event.get("text")
                if isinstance(text, str):
                    messages[-1] += text
            elif kind == "tool.started" and messages[-1]:
                messages.append("")
            elif kind in ("error", "run.failed"):
                message = event.get("message")
                if isinstance(message, str) and message.strip():
                    error = message
                elif not error:
                    error = kind
            elif kind == "turn.completed":
                stop_reason = event.get("stop_reason")
        return next((m.strip() for m in reversed(messages) if m.strip()), ""), session_id, error, stop_reason

    async def _execute_subprocess(self, cmd: List[str], cwd: Optional[str] = None) -> str:
        process = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=cwd or None, env=self._get_env(), start_new_session=True)
        try:
            stdout, stderr = await communicate(process, timeout=self.config.timeout_ms / 1000)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"AtomCode CLI timed out after {self.config.timeout_ms}ms") from exc
        if process.returncode != 0:
            raise subprocess.CalledProcessError(
                process.returncode, self._shown(cmd), stdout.decode(errors="replace"), stderr)
        return stdout.decode(errors="replace")

    def _get_env(self) -> Dict[str, str]:
        return {**{k: v for k, v in os.environ.items() if k not in self.config.clear_env}, **self.config.env}
