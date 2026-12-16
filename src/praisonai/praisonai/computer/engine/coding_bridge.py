"""Lazy bridge from Computer Use router to ``praisonai_code.cli_backends``.

Routes coding, IDE, refactoring, git, and test intents — as well as explicit
``@claude``, ``@codex``, and ``@praisonai-code`` voice/text cues — directly to
PraisonAI's coding CLI backends without importing ``praisonai_code`` at module
import time.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import logging
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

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
    "claude-code": "claude-code",
    "codex": "codex",
    "codex-cli": "codex-cli",
    "praisonai-code": "praisonai-code",
    "praisonai_code": "praisonai-code",
    "praisonaicode": "praisonai-code",
    "gemini": "gemini",
    "gemini-cli": "gemini-cli",
    "grok": "grok",
    "grok-cli": "grok-cli",
}

# Canonical registry IDs in ``praisonai_code.cli_backends.registry``.
_BACKEND_REGISTRY_IDS: Dict[str, str] = {
    "claude": "claude-code",
    "claude-code": "claude-code",
    "praisonai-code": "claude-code",
    "praisonai_code": "claude-code",
    "praisonaicode": "claude-code",
    "codex": "codex-cli",
    "codex-cli": "codex-cli",
    "gemini": "gemini-cli",
    "gemini-cli": "gemini-cli",
    "grok": "grok-cli",
    "grok-cli": "grok-cli",
}


def _run_awaitable_sync(value: Any) -> Any:
    """Resolve an awaitable synchronously, safely even inside a running event loop."""
    if not inspect.isawaitable(value):
        return value

    async def _await_it() -> Any:
        return await value

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_await_it())

    result_box: Dict[str, Any] = {}
    error_box: Dict[str, BaseException] = {}

    def _runner() -> None:
        try:
            result_box["value"] = asyncio.run(_await_it())
        except BaseException as exc:  # noqa: BLE001
            error_box["exc"] = exc

    worker = threading.Thread(target=_runner, name="coding-bridge-await", daemon=True)
    worker.start()
    worker.join()
    if "exc" in error_box:
        raise error_box["exc"]
    return result_box.get("value")


def _extract_backend_outcome(out: Any) -> Tuple[bool, str, str, Dict[str, Any]]:
    """Extract ``(success, output_text, error_text, extra_metadata)`` from a backend result."""
    if isinstance(out, CodingBridgeResult):
        return out.success, out.output, out.error, dict(out.metadata)
    if out is None:
        return True, "", "", {}
    if isinstance(out, Mapping):
        err = out.get("error") or ""
        rc = out.get("return_code", out.get("returncode", out.get("exit_code")))
        text_val = None
        for key in ("content", "output", "stdout", "text"):
            if key in out and out[key] is not None:
                text_val = out[key]
                break
        if "success" in out and isinstance(out["success"], bool):
            ok = out["success"]
        else:
            ok = not bool(err) and (rc is None or rc == 0)
        if not ok and not err:
            err = str(out.get("stderr") or (f"Backend exited with status {rc}" if rc is not None else "backend_failed"))
        extra: Dict[str, Any] = {}
        if rc is not None:
            extra["return_code"] = rc
        return ok, str(text_val) if text_val is not None else "", str(err), extra

    # Handle CliBackendResult / CompletedProcess / duck-typed result objects
    if any(hasattr(out, attr) for attr in ("content", "output", "stdout", "text", "error", "returncode", "exit_code")):
        meta = getattr(out, "metadata", None)
        err = getattr(out, "error", None) or ""
        rc = getattr(out, "returncode", None)
        if rc is None:
            rc = getattr(out, "exit_code", None)
        if rc is None and isinstance(meta, Mapping):
            rc = meta.get("return_code", meta.get("returncode", meta.get("exit_code")))

        text_val = None
        for attr in ("content", "output", "stdout", "text"):
            if hasattr(out, attr):
                cand = getattr(out, attr)
                if cand is not None:
                    text_val = cand
                    break

        if hasattr(out, "success") and isinstance(getattr(out, "success"), bool):
            ok = getattr(out, "success")
        else:
            ok = not bool(err) and (rc is None or rc == 0)

        if not ok and not err:
            stderr = getattr(out, "stderr", "")
            err = str(stderr) if stderr else (f"Backend exited with status {rc}" if rc is not None else "backend_failed")

        extra = dict(meta) if isinstance(meta, Mapping) else {}
        if rc is not None:
            extra.setdefault("return_code", rc)
        session_id = getattr(out, "session_id", None)
        if session_id is not None:
            extra.setdefault("session_id", session_id)
        return ok, str(text_val) if text_val is not None else "", str(err), extra

    return True, str(out), "", {}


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

    @staticmethod
    def resolve_registry_backend_id(backend_name: str) -> str:
        """Map a user-facing cue/alias to its canonical ``cli_backends`` registry ID."""
        norm = (backend_name or "claude").strip().lower()
        return _BACKEND_REGISTRY_IDS.get(norm, norm)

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
            raw = _run_awaitable_sync(raw)
            if isinstance(raw, CodingBridgeResult):
                return raw
            ok, out_text, err_text, extra_meta = _extract_backend_outcome(raw)
            meta = {"cwd": cwd, "via": "custom_executor", **extra_meta}
            return CodingBridgeResult(
                success=ok,
                backend=chosen,
                output=out_text,
                error=err_text,
                metadata=meta,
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

        backend_id = self.resolve_registry_backend_id(chosen)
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
                    metadata={"backend_id": backend_id},
                )
            resolved_out = _run_awaitable_sync(out)
            ok, out_text, err_text, extra_meta = _extract_backend_outcome(resolved_out)
            meta = {"backend_id": backend_id, "cwd": cwd, "via": "cli_backends", **extra_meta}
            return CodingBridgeResult(
                success=ok,
                backend=chosen,
                output=out_text,
                error=err_text,
                metadata=meta,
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
