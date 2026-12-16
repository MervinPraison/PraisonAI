"""Lazy bridge from Computer Use router to ``praisonai_code.cli_backends``.

Routes coding, IDE, refactoring, git, and test intents — as well as explicit
``@claude``, ``@codex``, and ``@praisonai-code`` voice/text cues — directly to
PraisonAI's coding CLI backends without importing ``praisonai_code`` at module
import time.
"""

from __future__ import annotations

import importlib.util
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

_VOICE_CUE_RE = re.compile(
    r"(?:^|\s)@(claude|codex|praisonai[-_]?code|gemini|grok)\b",
    re.IGNORECASE,
)

_CODING_INTENT_RE = re.compile(
    r"\b("
    r"refactor|pytest|unittest|cargo\s+test|npm\s+test|git\s+(?:diff|status|commit|push|pull|rebase|checkout|branch|log)|"
    r"fix\s+(?:the\s+)?(?:bug|test|tests|build|lint|type\s*error|syntax\s*error)|"
    r"run\s+(?:the\s+)?(?:tests|unit\s+tests|pytest|linter|build)|"
    r"edit\s+(?:the\s+)?code|write\s+(?:a\s+)?(?:unit\s+)?test|code\s+review|"
    r"vscode|cursor\s+ide|pull\s+request|create\s+pr"
    r")\b",
    re.IGNORECASE,
)

_CUE_ALIASES: Dict[str, str] = {
    "claude": "claude",
    "codex": "codex",
    "praisonai-code": "praisonai-code",
    "praisonai_code": "praisonai-code",
    "praisonaicode": "praisonai-code",
    "gemini": "gemini",
    "grok": "grok",
}


def is_coding_agent_available() -> bool:
    """Return True if ``praisonai_code.cli_backends`` is discoverable without importing it."""
    try:
        return importlib.util.find_spec("praisonai_code.cli_backends") is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def detect_coding_agent_cue(task: str) -> Optional[str]:
    """Extract an explicit ``@claude`` / ``@codex`` / ``@praisonai-code`` cue if present."""
    if not task:
        return None
    match = _VOICE_CUE_RE.search(task)
    if not match:
        return None
    raw = match.group(1).strip().lower()
    return _CUE_ALIASES.get(raw, raw)


def is_coding_intent(task: str) -> bool:
    """Return True if ``task`` expresses a coding/IDE/refactor/git/test intent or cue."""
    if not task:
        return False
    if detect_coding_agent_cue(task) is not None:
        return True
    return bool(_CODING_INTENT_RE.search(task))


def strip_coding_cue(task: str) -> Tuple[Optional[str], str]:
    """Return ``(backend_name_or_None, prompt_without_cue)``."""
    cue = detect_coding_agent_cue(task)
    if cue is None:
        return None, (task or "").strip()
    cleaned = _VOICE_CUE_RE.sub(" ", task, count=1).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cue, cleaned


@dataclass(frozen=True)
class CodingBridgeResult:
    """Result returned by :class:`CodingAgentBridge.execute`."""

    success: bool
    backend: str
    output: str = ""
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


class CodingAgentBridge:
    """Lazy dispatcher to ``praisonai_code.cli_backends`` for coding intents."""

    def __init__(
        self,
        *,
        default_backend: str = "claude",
        executor: Optional[Callable[..., Any]] = None,
        available_override: Optional[bool] = None,
    ) -> None:
        self.default_backend = str(default_backend or "claude").strip().lower()
        self._executor = executor
        self._available_override = available_override

    @property
    def available(self) -> bool:
        if self._available_override is not None:
            return self._available_override
        if self._executor is not None:
            return True
        return is_coding_agent_available()

    def resolve_backend_name(self, task: str, backend: Optional[str] = None) -> str:
        if backend:
            norm = backend.strip().lower()
            return _CUE_ALIASES.get(norm, norm)
        cue = detect_coding_agent_cue(task)
        if cue:
            return cue
        return self.default_backend

    def execute(
        self,
        task: str,
        *,
        backend: Optional[str] = None,
        cwd: Optional[str] = None,
        **kwargs: Any,
    ) -> CodingBridgeResult:
        """Dispatch ``task`` to the configured or lazily resolved coding CLI backend."""
        cue, prompt = strip_coding_cue(task)
        chosen = self.resolve_backend_name(task, backend=backend or cue)

        if self._executor is not None:
            try:
                raw = self._executor(prompt, backend=chosen, cwd=cwd, **kwargs)
            except TypeError:
                raw = self._executor(prompt)
            if isinstance(raw, CodingBridgeResult):
                return raw
            return CodingBridgeResult(
                success=True,
                backend=chosen,
                output=str(raw) if raw is not None else "",
                metadata={"cwd": cwd, "via": "custom_executor"},
            )

        try:
            from praisonai_code.cli_backends import resolve_cli_backend
        except ImportError as exc:
            logger.warning("praisonai_code.cli_backends unavailable: %s", exc)
            return CodingBridgeResult(
                success=False,
                backend=chosen,
                error=f"praisonai_code.cli_backends unavailable: {exc}",
            )

        backend_id = "claude" if chosen == "praisonai-code" else chosen
        try:
            cli_backend = resolve_cli_backend(backend_id)
            if hasattr(cli_backend, "execute"):
                out = cli_backend.execute(prompt, **({"cwd": cwd} if cwd else {}), **kwargs)
            elif callable(cli_backend):
                out = cli_backend(prompt, **kwargs)
            else:
                return CodingBridgeResult(
                    success=False,
                    backend=chosen,
                    error=f"Resolved backend {backend_id!r} has no execute() method",
                )
            return CodingBridgeResult(
                success=True,
                backend=chosen,
                output=str(out) if out is not None else "",
                metadata={"backend_id": backend_id, "cwd": cwd, "via": "cli_backends"},
            )
        except Exception as exc:
            logger.warning("CodingAgentBridge execution failed on %s: %s", backend_id, exc)
            return CodingBridgeResult(
                success=False,
                backend=chosen,
                error=str(exc),
                metadata={"backend_id": backend_id},
            )


__all__ = [
    "CodingBridgeResult",
    "CodingAgentBridge",
    "is_coding_agent_available",
    "detect_coding_agent_cue",
    "is_coding_intent",
    "strip_coding_cue",
]
