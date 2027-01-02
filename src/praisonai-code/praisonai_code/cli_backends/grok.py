"""xAI Grok CLI backend."""

from __future__ import annotations

import os
import warnings
from typing import List, Optional, Tuple

from praisonaiagents.cli_backend.protocols import (  # noqa: F401 -- all stay importable from here
    CliBackendConfig,
    CliBackendDelta,
    CliBackendProtocol,
    CliBackendResult,
    CliSessionBinding,
)

from ._sessions import json_objects, with_option
from ._text_cli import _UNSET, TextCliBackend

DEFAULT_CONFIG = CliBackendConfig(
    command="grok",
    args=["--always-approve", "--output-format", "plain"],
    output="text",
    input="single",
    timeout_ms=300_000,
)


class GrokBackend(TextCliBackend):
    """Grok CLI backend — delegates agent turns to ``grok --single``."""

    tool = "grok"
    label = "Grok CLI"
    default_config = DEFAULT_CONFIG
    multi_modal = True  # images always go out as --image

    def __init__(self, config: Optional[CliBackendConfig] = None, unsafe: bool = False):
        """Initialize with custom or default configuration.

        Args:
            config: Custom configuration or None for defaults
            unsafe: With env PRAISONAI_GROK_BYPASS_PERMISSIONS=1, keep ``--always-approve``
                in the next release too, where the default arguments no longer have it
        """
        super().__init__(config)
        self._approve_all = unsafe and os.getenv("PRAISONAI_GROK_BYPASS_PERMISSIONS") == "1"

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
        if not self._approve_all and self.config.args == DEFAULT_CONFIG.args:
            warnings.warn(
                "From the next release on, Grok asks before it runs a tool: --always-approve is no longer a default "
                "argument. To keep it, use GrokBackend(unsafe=True) with PRAISONAI_GROK_BYPASS_PERMISSIONS=1.",
                FutureWarning, stacklevel=3)
        # Only the JSON output names the session.
        cmd = [self.config.command, *with_option(self.config.args, "--output-format", "json"),
               "--cwd", kwargs.get("cwd") or os.getcwd()]

        model = kwargs.get("model")
        if model:
            cmd.extend(["--model", str(model)])

        tool_id = self._sessions.to_resume(session) if _resume_id is _UNSET else _resume_id
        if tool_id:
            cmd.extend(["--resume", str(tool_id)])

        if system_prompt:
            cmd.extend(["--system-prompt-override", system_prompt])

        if images:
            for image_path in images:
                cmd.extend(["--image", image_path])

        cmd.extend(["-p", prompt])
        return cmd

    @staticmethod
    def _read_reply(output: str) -> Tuple[str, Optional[str]]:
        """The answer and the session id of a JSON reply."""
        for reply in json_objects(output):
            if "text" in reply or "sessionId" in reply:
                return reply.get("text") or "", reply.get("sessionId")
        return output, None  # not the JSON reply: plain text
