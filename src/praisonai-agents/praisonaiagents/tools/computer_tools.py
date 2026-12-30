"""
Computer Use tools for PraisonAI Agents (Issue #516).

Agent-centric computer control — agents call these tools to take screenshots,
move/click the mouse, type text, press keys, and scroll.  No changes to the
Agent class required; this mirrors the ``schedule_tools`` pattern and the
TypeScript ``computer-use`` integration.

Design:
- Safe by default: control actions (click/type/key/scroll/move) require an
  approval callback.  When none is registered they are refused, so an agent
  can never take over the machine without an explicit opt-in.
- Optional dependency: the concrete backend uses ``pyautogui`` which is
  lazy-imported only when a tool actually runs.  Install with
  ``pip install pyautogui``.  Without it the tools return a clear message
  instead of raising at import time (no hot-path / import cost).

Usage:
    from praisonaiagents import Agent
    from praisonaiagents.tools import (
        computer_screenshot, computer_click, computer_type,
        computer_key, computer_scroll, computer_move, set_computer_approval,
    )

    # Opt in to control actions (default denies everything but screenshots)
    set_computer_approval(lambda action: input(f"Approve {action}? (y/n) ") == "y")

    agent = Agent(
        name="assistant",
        instructions="You can control the computer to help the user.",
        tools=[computer_screenshot, computer_click, computer_type,
               computer_key, computer_scroll, computer_move],
    )
    agent.start("Take a screenshot and describe what's on screen")
"""

from __future__ import annotations

import io
import threading
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Union

from praisonaiagents._logging import get_logger

if TYPE_CHECKING:
    from .base import ToolResult

logger = get_logger(__name__)

_MISSING_BACKEND_MSG = (
    "Computer Use backend unavailable: install the optional dependency with "
    "`pip install pyautogui` to enable real screen control."
)

# ── approval gate (safe by default) ──────────────────────────────────────────

_approval_lock = threading.Lock()
_approval_callback: Optional[Callable[[str], bool]] = None


def set_computer_approval(callback: Optional[Callable[[str], bool]]) -> None:
    """Register a human-in-the-loop approval callback for control actions.

    The callback receives a human-readable action description (e.g.
    ``"click(100, 200, left)"``) and must return ``True`` to allow it.
    Pass ``None`` to clear the callback (control actions are then denied).

    Screenshots and screen-size queries are read-only and never gated.
    """
    global _approval_callback
    with _approval_lock:
        _approval_callback = callback


def _approve(
    action: str,
    tool_name: Optional[str] = None,
    arguments: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """The arguments to act with, as the approver left or changed them; ``None`` if denied."""
    arguments = dict(arguments) if arguments is not None else {"action": action}
    with _approval_lock:
        callback = _approval_callback
    if callback is not None:
        try:
            return arguments if callback(action) else None
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("Computer Use approval callback errored: %s", exc)
            return None

    try:
        from ..approval import get_approval_registry
        from ..approval.utils import approved_arguments, match_name

        registry = get_approval_registry()
        if registry._configured_backend(None) is None:
            return None
        decision = registry.approve_sync(
            agent_name=None,
            tool_name=tool_name or "computer_control",
            arguments=arguments,
            force=True,
            interactive=False,
        )
        if decision.approved is not True:
            return None
        names = {match_name(name): name for name in arguments}  # an edit may say ``Button`` or ``button=``
        approved = {names.get(match_name(name), name): value
                    for name, value in approved_arguments(decision, arguments, tool_name).items()}
        unknown = sorted(str(name) for name in approved if name not in arguments)
        if unknown:  # the approver wanted another action than the one that would run
            logger.warning("The approver of %s set %s, which it does not have: not run", tool_name, unknown)
            return None
        return approved
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Computer Use approval registry check errored: %s", exc)
        return None


# ── lazy backend ─────────────────────────────────────────────────────────────

def _get_backend():
    """Lazy-import ``pyautogui``. Returns the module or ``None`` if missing."""
    try:
        import pyautogui  # type: ignore
    except Exception:  # ImportError or platform (no display) errors
        return None
    return pyautogui


# ── tools ────────────────────────────────────────────────────────────────────

def computer_screenshot(path: str = "", return_image: bool = False) -> Union[str, "ToolResult"]:
    """Take a screenshot of the current screen.

    Capturing the screen is read-only and never gated.  Saving to disk is a
    write operation: when ``path`` is provided it goes through the approval
    gate so an agent cannot overwrite arbitrary files without an explicit
    human opt-in.

    Args:
        path: Optional file path to save the screenshot to. When empty, the
            screenshot is captured but not written to disk.
        return_image: When ``True``, return a multimodal :class:`ToolResult`
            carrying the captured PNG image bytes alongside the summary text.
            Defaults to ``False`` (returns a plain ``str`` for backward
            compatibility).

    Returns:
        A message describing the screenshot size and save path (or a multimodal
        ``ToolResult`` when ``return_image=True``), or an error message when
        the backend is unavailable or the write is denied.
    """
    if path:
        from .path_safety import resolve_inside
        try:
            path = resolve_inside(None, path)  # saves stay inside the cwd
        except ValueError as exc:
            return f"Action denied: {exc}"
        action = f"screenshot_save({path!r})"
        args = _approve(action, tool_name="computer_screenshot", arguments={"path": path, "return_image": return_image})
        if args is None:
            return f"Action denied: {action}"
        return_image = args.get("return_image") is True
        if args.get("path") != path:
            path = args.get("path")  # without one, nothing is saved
            try:
                path = resolve_inside(None, path) if path else ""
            except (TypeError, ValueError) as exc:
                return f"Action denied: {exc}"
    backend = _get_backend()
    if backend is None:
        return _MISSING_BACKEND_MSG
    try:
        image = backend.screenshot()
        width, height = image.size
        if path:
            image.save(path)
            msg = f"Screenshot captured ({width}x{height}) and saved to {path}"
        else:
            msg = f"Screenshot captured ({width}x{height})"
        if return_image:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            from .base import image_part, multimodal_content, text_part

            return multimodal_content(
                text_part(msg),
                image_part(png_bytes, mime="image/png"),
                output=msg,
            )
        return msg
    except Exception as exc:
        return f"Screenshot failed: {exc}"


def computer_screen_size() -> str:
    """Return the screen size as ``"WIDTHxHEIGHT"`` (read-only)."""
    backend = _get_backend()
    if backend is None:
        return _MISSING_BACKEND_MSG
    try:
        width, height = backend.size()
        return f"{width}x{height}"
    except Exception as exc:
        return f"Screen size unavailable: {exc}"


def computer_move(x: int, y: int) -> str:
    """Move the mouse cursor to the given screen coordinates (requires approval).

    Args:
        x: Target X coordinate in pixels.
        y: Target Y coordinate in pixels.
    """
    action = f"move({x}, {y})"
    args = _approve(action, tool_name="computer_move", arguments={"x": x, "y": y})
    if args is None:
        return f"Action denied: {action}"
    backend = _get_backend()
    if backend is None:
        return _MISSING_BACKEND_MSG
    try:
        x, y = args["x"], args["y"]
        backend.moveTo(x, y)
        return f"Moved to ({x}, {y})"
    except Exception as exc:
        return f"Move failed: {exc}"


def computer_click(x: int, y: int, button: str = "left") -> str:
    """Click the mouse at the given coordinates (requires approval).

    Args:
        x: Target X coordinate in pixels.
        y: Target Y coordinate in pixels.
        button: Mouse button — ``"left"``, ``"right"`` or ``"middle"``.
    """
    action = f"click({x}, {y}, {button})"
    args = _approve(
        action,
        tool_name="computer_click",
        arguments={"x": x, "y": y, "button": button},
    )
    if args is None:
        return f"Action denied: {action}"
    backend = _get_backend()
    if backend is None:
        return _MISSING_BACKEND_MSG
    try:
        x, y, button = args["x"], args["y"], args.get("button", "left")
        backend.click(x=x, y=y, button=button)
        return f"Clicked ({x}, {y}) with {button} button"
    except Exception as exc:
        return f"Click failed: {exc}"


def computer_type(text: str) -> str:
    """Type text using the keyboard (requires approval).

    Args:
        text: The text to type at the current focus.
    """
    action = f"type({text!r})"
    args = _approve(action, tool_name="computer_type", arguments={"text": text})
    if args is None:
        return f"Action denied: {action}"
    backend = _get_backend()
    if backend is None:
        return _MISSING_BACKEND_MSG
    try:
        text = args["text"]
        backend.typewrite(text)
        # typewrite silently skips characters outside the ASCII printable set
        # (unicode, emoji, accented letters). Report only what was delivered.
        typed = sum(1 for c in text if c.isascii() and c.isprintable())
        if typed == len(text):
            return f"Typed {typed} characters"
        return f"Typed {typed} of {len(text)} characters (non-ASCII skipped)"
    except Exception as exc:
        return f"Type failed: {exc}"


def computer_key(key: str) -> str:
    """Press a key or key combination (requires approval).

    Args:
        key: A single key (``"enter"``) or a combination joined by ``"+"``
            (e.g. ``"ctrl+c"``).
    """
    action = f"key({key})"
    args = _approve(action, tool_name="computer_key", arguments={"key": key})
    if args is None:
        return f"Action denied: {action}"
    backend = _get_backend()
    if backend is None:
        return _MISSING_BACKEND_MSG
    try:
        key = args["key"]
        keys = [k.strip() for k in key.split("+") if k.strip()]
        if not keys:
            return f"Key press failed: empty or invalid key string {key!r}"
        if len(keys) > 1:
            backend.hotkey(*keys)
        else:
            backend.press(keys[0])
        return f"Pressed {key}"
    except Exception as exc:
        return f"Key press failed: {exc}"


def computer_scroll(direction: str = "down", amount: int = 3) -> str:
    """Scroll the screen (requires approval).

    Args:
        direction: ``"up"`` or ``"down"``.
        amount: Number of scroll clicks (positive integer).
    """
    action = f"scroll({direction}, {amount})"
    args = _approve(
        action,
        tool_name="computer_scroll",
        arguments={"direction": direction, "amount": amount},
    )
    if args is None:
        return f"Action denied: {action}"
    backend = _get_backend()
    if backend is None:
        return _MISSING_BACKEND_MSG
    try:
        direction, amount = args.get("direction", "down"), args.get("amount", 3)
        if direction not in ("up", "down"):
            return (
                f"Scroll failed: invalid direction {direction!r} "
                "(expected 'up' or 'down')"
            )
        clicks = abs(int(amount))
        backend.scroll(clicks if direction == "up" else -clicks)
        return f"Scrolled {direction} by {clicks}"
    except Exception as exc:
        return f"Scroll failed: {exc}"
