"""OpenAI Codex CLI backend."""

from __future__ import annotations

import json
import os
from typing import List, Optional, Tuple

from praisonaiagents.cli_backend.protocols import (  # noqa: F401 -- all stay importable from here
    CliBackendConfig,
    CliBackendDelta,
    CliBackendProtocol,
    CliBackendResult,
    CliSessionBinding,
)

from ._sessions import json_objects
from ._text_cli import _UNSET, TextCliBackend

DEFAULT_CONFIG = CliBackendConfig(
    command="codex",
    args=["exec", "--skip-git-repo-check"],
    output="text",
    input="arg",
    clear_env=["OPENAI_API_KEY"],
    timeout_ms=300_000,
)


class CodexBackend(TextCliBackend):
    """Codex CLI backend — delegates agent turns to ``codex exec``."""

    tool = "codex"
    label = "Codex CLI"
    default_config = DEFAULT_CONFIG
    multi_modal = True  # images always go out as --image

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
