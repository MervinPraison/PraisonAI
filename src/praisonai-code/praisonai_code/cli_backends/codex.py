"""OpenAI Codex CLI backend."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
from typing import AsyncIterator, List, Optional, Tuple

from ._errors import called_process_error_message
from ._process import communicate
from ._sessions import ToolSessions, is_stale_session_error, json_objects, reported_error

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
    command="codex",
    args=["exec", "--skip-git-repo-check"],
    output="text",
    input="arg",
    clear_env=["OPENAI_API_KEY"],
    timeout_ms=300_000,
)


class CodexBackend:
    """Codex CLI backend — delegates agent turns to ``codex exec``."""

    def __init__(self, config: Optional[CliBackendConfig] = None):
        self.config = copy.deepcopy(config if config is not None else DEFAULT_CONFIG)
        self._sessions = ToolSessions("codex")

    def capabilities(self):
        from praisonaiagents.runtime.capabilities import RuntimeCapabilityMatrix

        # stream() yields one final block, so streaming_deltas stays False.
        return RuntimeCapabilityMatrix(
            basic_chat=True, async_execution=True,
            multi_modal=True,  # images always go out as --image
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
            content = await self._execute_subprocess(cmd)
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
                error=f"Codex CLI failed: {error_msg}",
                metadata={"command": cmd, "return_code": getattr(exc, "returncode", -1)},
            )
        except TimeoutError as exc:
            return CliBackendResult(
                content="",
                error=f"Codex CLI failed: {exc}",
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
        cmd = [self.config.command, *self.config.args]
        if "--json" not in cmd:
            cmd.append("--json")  # the only output that names the thread
        cmd.extend(["-C", kwargs.get("cwd") or os.getcwd()])

        # ``resume`` is a subcommand of ``exec``. Codex wants exec's own flags,
        # such as ``-C`` and ``--sandbox``, before it.
        thread_id = self._sessions.to_resume(session) if _resume_id is _UNSET else _resume_id
        if thread_id:
            cmd.extend(["resume", str(thread_id)])

        model = kwargs.get("model")
        if model:
            cmd.extend(["-m", str(model)])

        if system_prompt:
            # The value is parsed by the CLI as a TOML scalar; JSON string
            # escaping is TOML-basic-string compatible.
            cmd.extend(["-c", f"instructions={json.dumps(system_prompt)}"])

        if images:
            for image_path in images:
                cmd.extend(["--image", image_path])

        if self.config.input == "arg":
            # ``--image`` takes every word that follows; ``--`` ends its list.
            cmd.extend(["--", prompt])

        return cmd

    @staticmethod
    def _read_reply(output: str) -> Tuple[str, Optional[str]]:
        """The last agent message and the thread id of a ``--json`` run."""
        events = json_objects(output)
        if not any("type" in event for event in events):
            return output, None  # not the event stream: plain text
        answer, thread_id = "", None
        for event in events:
            item = event.get("item") or {}
            if event.get("type") == "thread.started":
                thread_id = event.get("thread_id")
            elif event.get("type") == "item.completed" and item.get("type") == "agent_message":
                answer = item.get("text") or ""
        return answer, thread_id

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
            raise TimeoutError(f"Codex CLI timed out after {self.config.timeout_ms}ms") from exc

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
