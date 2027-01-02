"""Google Gemini CLI backend."""

from __future__ import annotations

import logging
import os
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

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = CliBackendConfig(
    command="gemini",
    args=["--output-format", "text"],  # Safe by default - no auto-approve
    output="text",
    input="single",
    timeout_ms=300_000,
)


class GeminiBackend(TextCliBackend):
    """Gemini CLI backend — delegates agent turns to ``gemini -p``."""

    tool = "gemini"
    label = "Gemini CLI"
    default_config = DEFAULT_CONFIG
    runs_in_cwd = True

    def __init__(self, config: Optional[CliBackendConfig] = None, unsafe: bool = False):
        """Initialize with custom or default configuration.

        Args:
            config: Custom configuration or None for defaults
            unsafe: If True and env PRAISONAI_GEMINI_BYPASS_PERMISSIONS=1,
                auto-approve every tool call and skip folder trust
        """
        super().__init__(config)

        # Bypass requires both the explicit flag and the env opt-in
        if unsafe and os.getenv("PRAISONAI_GEMINI_BYPASS_PERMISSIONS") == "1":
            logger.warning("SECURITY WARNING: Gemini backend running with --yolo - all tool approvals disabled!")
            for flag in ("--yolo", "--skip-trust"):
                if flag not in self.config.args:
                    self.config.args.insert(0, flag)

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
