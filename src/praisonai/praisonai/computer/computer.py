"""Unified async/sync ``Computer`` facade delegating cleanly to ``ComputerTools`` and drivers."""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping, Optional, Sequence, Union

from praisonaiagents.computer.protocols import (
    ComputerDriverProtocol,
    VisualOverlayProtocol,
)

from .engine.latency import ExecutionMode
from .tools import ComputerTools

logger = logging.getLogger(__name__)


class _AwaitableDict(dict):
    """A ``dict`` subclass that can be used synchronously OR ``await``ed in async code."""

    def __await__(self):
        async def _resolve() -> "_AwaitableDict":
            return self

        return _resolve().__await__()


def _wrap_result(result: Any) -> Any:
    if isinstance(result, dict) and not isinstance(result, _AwaitableDict):
        return _AwaitableDict(result)
    return result


def _resolve_backend_driver(
    backend: str,
    mode: Union[ExecutionMode, str],
    driver_kwargs: Mapping[str, Any],
) -> ComputerDriverProtocol:
    """Resolve a backend string (``mock|host|bridge|docker|lume|auto``) to a driver."""
    from .drivers import create_driver

    key = str(backend or "auto").strip().lower()
    mode_str = mode.value if isinstance(mode, ExecutionMode) else str(mode or "guide").strip().lower()
    if key == "auto":
        key = "mock" if mode_str == "dry-run" else "auto"
    elif key == "host":
        key = "auto"

    if key in ("mock", "auto", "bridge", "macos", "darwin", "windows", "win32", "linux"):
        return create_driver(key, **dict(driver_kwargs))

    if key in ("docker", "lume"):
        # First check if drivers.create_driver natively supports docker/lume
        try:
            return create_driver(key, **dict(driver_kwargs))
        except ValueError as exc:
            logger.debug("create_driver(%r) unavailable directly: %s", key, exc)
        # Fallback to praisonai_sandbox lazy bridge when installed
        try:
            import praisonai_sandbox  # type: ignore

            factory = getattr(praisonai_sandbox, f"create_{key}_computer_driver", None)
            if callable(factory):
                return factory(**dict(driver_kwargs))
        except ImportError as exc:
            raise ImportError(
                f"Computer backend {key!r} requires optional sandbox driver support. "
                "Install praisonai-sandbox or configure backend='mock'|'host'|'bridge'."
            ) from exc
        raise ValueError(
            f"Computer backend {key!r} is not configured in this environment. "
            "Supported built-in backends: 'mock', 'host', 'bridge', 'docker', 'lume'."
        )

    return create_driver(key, **dict(driver_kwargs))


class Computer:
    """Ergonomic async/sync facade over :class:`ComputerTools` and OS/VM drivers.

    Usage (sync or async)::

        with Computer(backend="mock", mode="guide") as c:
            obs = c.observe()
            c.left_click(500, 400)

        async with Computer(backend="mock", mode="drive") as c:
            obs = await c.observe()
            await c.type_text("hello")
    """

    def __init__(
        self,
        *,
        backend: str = "auto",
        mode: Union[ExecutionMode, str] = ExecutionMode.GUIDE,
        model: Optional[str] = None,
        driver: Optional[ComputerDriverProtocol] = None,
        overlay: Optional[VisualOverlayProtocol] = None,
        app_scope: Optional[Sequence[str]] = None,
        ollama_base_url: Optional[str] = None,
        journal: Any = None,
        smart_screenshot: bool = False,
        verify_post_action: bool = False,
        driver_kwargs: Optional[Mapping[str, Any]] = None,
        **tools_kwargs: Any,
    ) -> None:
        self.backend = str(backend or "auto").strip().lower()
        resolved_driver = driver or _resolve_backend_driver(
            self.backend,
            mode,
            driver_kwargs or {},
        )
        self.tools = ComputerTools(
            mode=mode,
            driver=resolved_driver,
            overlay=overlay,
            app_scope=app_scope,
            model=model,
            ollama_base_url=ollama_base_url,
            journal=journal,
            smart_screenshot=smart_screenshot,
            verify_post_action=verify_post_action,
            **tools_kwargs,
        )
        self._closed: bool = False

    @property
    def mode(self) -> ExecutionMode:
        return self.tools.mode

    @property
    def driver(self) -> ComputerDriverProtocol:
        return self.tools.driver

    def screenshot(
        self,
        display_id: Optional[str] = None,
        *,
        return_image: bool = False,
    ) -> Any:
        """Capture a privacy-checked, secure-rect-masked screenshot frame.

        Delegates to ``observe_screen(include_a11y=False)`` so privacy pause
        checks and secure-rect masking always run before any bytes are cached
        or returned.
        """
        obs = self.tools.observe_screen(
            display_id=display_id,
            include_a11y=False,
            return_image=return_image,
        )
        if return_image:
            return obs
        if isinstance(obs, dict) and not obs.get("paused") and self.tools._last_frame is not None:
            obs = dict(obs)
            obs["image_bytes"] = self.tools._last_frame.image_bytes
        return _wrap_result(obs)

    def observe(
        self,
        display_id: Optional[str] = None,
        *,
        include_a11y: bool = True,
        return_image: bool = False,
    ) -> Any:
        """Observe the screen and optional redacted accessibility tree."""
        return _wrap_result(
            self.tools.observe_screen(
                display_id=display_id,
                include_a11y=include_a11y,
                return_image=return_image,
            )
        )

    def left_click(self, x: float, y: float, **kwargs: Any) -> Any:
        """Click at normalized NORM1000 coordinates ``(x, y)``."""
        return _wrap_result(self.tools.act("click", x=x, y=y, **kwargs))

    def right_click(self, x: float, y: float, **kwargs: Any) -> Any:
        """Right-click at normalized NORM1000 coordinates ``(x, y)``."""
        return _wrap_result(self.tools.act("right_click", x=x, y=y, **kwargs))

    def double_click(self, x: float, y: float, **kwargs: Any) -> Any:
        """Double-click at normalized NORM1000 coordinates ``(x, y)``."""
        return _wrap_result(self.tools.act("double_click", x=x, y=y, **kwargs))

    def type_text(self, text: str, **kwargs: Any) -> Any:
        """Type ``text`` into the currently focused control."""
        return _wrap_result(self.tools.act("type", text=text, **kwargs))

    def press(self, key: str, **kwargs: Any) -> Any:
        """Press a single key (e.g. ``'return'``, ``'escape'``, ``'tab'``)."""
        return _wrap_result(self.tools.act("press", key=key, **kwargs))

    def hotkey(self, *keys: str, **kwargs: Any) -> Any:
        """Trigger a keyboard shortcut chord (e.g. ``hotkey('cmd', 'c')``)."""
        return _wrap_result(self.tools.act("hotkey", keys=keys, **kwargs))

    def act(
        self,
        verb: str,
        x: Optional[float] = None,
        y: Optional[float] = None,
        text: str = "",
        key: str = "",
        keys: Optional[Sequence[str]] = None,
        target_ref: Optional[str] = None,
        generation_id: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """Execute a structured computer action through ``LatencyEngine``."""
        return _wrap_result(
            self.tools.act(
                verb=verb,
                x=x,
                y=y,
                text=text,
                key=key,
                keys=keys,
                target_ref=target_ref,
                generation_id=generation_id,
                **kwargs,
            )
        )

    def guide(
        self,
        instruction: str = "",
        x: Optional[float] = None,
        y: Optional[float] = None,
        label: str = "",
        kind: str = "pulse",
        ttl_ms: int = 4000,
        target_ref: Optional[str] = None,
    ) -> Any:
        """Render non-destructive visual guidance without dispatching OS input."""
        return _wrap_result(
            self.tools.guide(
                instruction=instruction,
                x=x,
                y=y,
                label=label,
                kind=kind,
                ttl_ms=ttl_ms,
                target_ref=target_ref,
            )
        )

    def observe_region(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        *,
        display_id: Optional[str] = None,
        return_image: bool = False,
    ) -> Any:
        """Capture and crop a high-resolution NORM1000 region of interest."""
        return _wrap_result(
            self.tools.observe_region(
                x=x,
                y=y,
                width=width,
                height=height,
                display_id=display_id,
                return_image=return_image,
            )
        )

    def wait_for_change(
        self,
        timeout_ms: int = 5000,
        poll_ms: int = 100,
        *,
        display_id: Optional[str] = None,
    ) -> Any:
        """Poll the display until FrameGate detects a visual change or timeout expires."""
        return _wrap_result(
            self.tools.wait_for_change(
                timeout_ms=timeout_ms,
                poll_ms=poll_ms,
                display_id=display_id,
            )
        )

    def run_command(
        self,
        instruction: str,
        *,
        target_ref: Optional[str] = None,
    ) -> Any:
        """Resolve and execute a natural-language or DSL computer command."""
        return _wrap_result(
            self.tools.perform_action(instruction, target_ref=target_ref)
        )

    def close(self) -> Dict[str, Any]:
        """Stop session, release modifiers, clear overlays, close driver, and finalize journal."""
        if self._closed:
            return {"stopped": True, "already_closed": True}
        self._closed = True
        stop_info = self.tools.stop_computer_session()
        try:
            self.tools.driver.close()
        except Exception as exc:
            logger.warning("Driver close failed: %s", exc)
        if self.tools.journal is not None and hasattr(self.tools.journal, "finalize"):
            try:
                self.tools.journal.finalize(status="completed")
            except Exception as exc:
                logger.debug("Journal finalize failed on Computer.close: %s", exc)
        return stop_info

    def __enter__(self) -> "Computer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    async def __aenter__(self) -> "Computer":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = ["Computer"]
