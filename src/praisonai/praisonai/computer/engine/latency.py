"""4-Tier Latency Engine orchestrating T0 instant grammar through T3 VLM/Realtime."""

from __future__ import annotations

import hashlib
import inspect
import logging
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple

from praisonaiagents.computer.protocols import (
    A11yNode,
    A11yTree,
    ActionResult,
    ComputerAction,
    ComputerDriverProtocol,
    ConfirmPillRequest,
    FrameEnvelope,
    OverlayAnnotation,
    VisualOverlayProtocol,
)

from .decider import System1Decider
from .motor import MotorAdapter
from .stream_guard import IdempotencyLock
from .verify import PostActionVerifier, VerificationVerdict

logger = logging.getLogger(__name__)


class ExecutionMode(str, Enum):
    """Safety/control modes governing whether OS input may be dispatched."""

    DRY_RUN = "dry-run"
    GUIDE = "guide"
    REVIEW = "review"
    BACKGROUND = "background"
    DRIVE = "drive"


_READ_ONLY_VERBS = frozenset(
    {"observe", "screenshot", "snapshot", "wait", "inspect", "stop", "annotate", "clear_overlay"}
)
_PHYSICAL_POINT_VERBS = frozenset(
    {"click", "double_click", "right_click", "move", "drag", "scroll"}
)

_BROWSER_APPS = frozenset(
    {
        "safari",
        "chrome",
        "google chrome",
        "chromium",
        "arc",
        "firefox",
        "brave",
        "brave browser",
        "edge",
        "microsoft edge",
        "opera",
        "vivaldi",
        "orion",
        "zen",
        "zen browser",
        "duckduckgo",
        "comet",
        "dia",
    }
)

_KEY_ALIASES: Dict[str, str] = {
    "enter": "return",
    "return": "return",
    "esc": "escape",
    "escape": "escape",
    "tab": "tab",
    "space": "space",
    "backspace": "backspace",
    "delete": "delete",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "pageup": "page_up",
    "page_up": "page_up",
    "pagedown": "page_down",
    "page_down": "page_down",
    "home": "home",
    "end": "end",
}

_COMPOSITE_CONNECTOR_RE = re.compile(r"(?:;|\b(?:and|then)\b)", re.IGNORECASE)
_LAUNCH_COMPOUND_RE = re.compile(
    r"(?:\s+(?:and|then|to)\s+\S|\b(?:click|type)\s+)",
    re.IGNORECASE,
)
_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|ok|okay|please|kindly)[,\s]+|(?:can|could|would|will)\s+you(?:\s+please)?[,\s]+)+",
    re.IGNORECASE,
)
_POLITE_SUFFIX_RE = re.compile(r"(?:[,\s]+please)+$", re.IGNORECASE)
_LAUNCH_TARGET_PREFIX_RE = re.compile(
    r"^(?:the|my|a|an|this|our|up)\s+",
    re.IGNORECASE,
)
_APP_SUFFIX_RE = re.compile(r"\s+(?:app|application)$", re.IGNORECASE)
_BARE_LAUNCH_DETERMINERS = frozenset({"the", "my", "a", "an", "this", "our", "up"})
_NON_APP_TARGETS = frozenset(
    {
        "downloads",
        "desktop",
        "documents",
        "pictures",
        "movies",
        "home",
        "trash",
        "email",
        "inbox",
        "folder",
        "file",
        "window",
        "tab",
        "new tab",
        "new window",
        "link",
        "page",
        "menu",
        "document",
        "it",
        "this",
        "that",
        "up",
    }
)
_APP_ALIASES: Dict[str, str] = {
    "terminal": "Terminal",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "finder": "Finder",
    "notes": "Notes",
    "slack": "Slack",
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "calculator": "Calculator",
    "calendar": "Calendar",
    "messages": "Messages",
    "mail": "Mail",
    "spotify": "Spotify",
    "iterm": "iTerm",
    "iterm2": "iTerm",
    "firefox": "Firefox",
    "brave": "Brave Browser",
    "brave browser": "Brave Browser",
    "arc": "Arc",
    "xcode": "Xcode",
    "notion": "Notion",
    "figma": "Figma",
    "discord": "Discord",
    "music": "Music",
    "photos": "Photos",
    "preview": "Preview",
    "textedit": "TextEdit",
    "text edit": "TextEdit",
    "activity monitor": "Activity Monitor",
}
_SAFE_APP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._+&-]{0,59}$")
_URL_HINT_RE = re.compile(
    r"^(?:https?://\S+|[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/\S*)?)$",
    re.IGNORECASE,
)


def _is_known_or_installed_app(
    target: str,
    platform_name: Optional[str] = None,
) -> Optional[str]:
    """Return canonical app name iff *target* is a known alias or verified installed app.

    Never returns a value for generic nouns, folders, or unverified targets
    (e.g. ``"Downloads"``, ``"Downloads Folder"``, ``"email"``, ``"my budget spreadsheet"``)
    so those route cleanly to the VLM planner instead of hijacking Tier-0 launch.
    """
    cleaned = str(target or "").strip().strip("\"'")
    if not cleaned:
        return None
    cleaned = _APP_SUFFIX_RE.sub("", cleaned).strip()
    if cleaned.lower().endswith(".app"):
        cleaned = cleaned[:-4].strip()
    if not cleaned or len(cleaned) > 60 or len(cleaned.split()) > 4:
        return None
    if any(ch in cleaned for ch in ("/", "\\", "~")):
        return None

    low = re.sub(r"\s+", " ", cleaned).lower()
    if low in _NON_APP_TARGETS:
        return None

    plat = str(platform_name or sys.platform).strip().lower()
    is_darwin = plat.startswith("darwin") or plat == "macos"

    if low in ("settings", "system settings", "system preferences"):
        return "System Settings" if is_darwin else "Settings"
    if low == "zoom":
        return "zoom.us" if is_darwin else "Zoom"
    if low in _APP_ALIASES:
        return _APP_ALIASES[low]

    if is_darwin and _SAFE_APP_NAME_RE.match(cleaned):
        app_dirs = (
            "/Applications",
            "/System/Applications",
            "/System/Applications/Utilities",
            os.path.expanduser("~/Applications"),
        )
        for app_dir in app_dirs:
            direct = os.path.join(app_dir, f"{cleaned}.app")
            if os.path.isdir(direct):
                return cleaned
            try:
                with os.scandir(app_dir) as entries:
                    for entry in entries:
                        name = entry.name
                        if name.lower().endswith(".app") and name[:-4].lower() == low:
                            if entry.is_dir():
                                return name[:-4]
            except OSError:
                continue

    return None


def _normalize_launch_target(
    raw_target: str,
    platform_name: Optional[str] = None,
) -> Optional[Tuple[str, bool]]:
    """Normalize a single-intent Tier-0 launch target into ``(target, is_url)`` or ``None``."""
    target = re.sub(r"[.!?]+$", "", (raw_target or "").strip()).strip()
    target = _POLITE_SUFFIX_RE.sub("", target).strip()
    if not target:
        return None
    if _COMPOSITE_CONNECTOR_RE.search(target) or _LAUNCH_COMPOUND_RE.search(target):
        return None
    while True:
        updated = _LAUNCH_TARGET_PREFIX_RE.sub("", target).strip()
        if updated == target:
            break
        target = updated
    target = re.sub(r"[.!?]+$", "", target).strip().strip("\"'")
    if not target or target.lower() in _BARE_LAUNCH_DETERMINERS:
        return None
    is_url = bool(_URL_HINT_RE.match(target))
    if is_url:
        return target, True
    canonical = _is_known_or_installed_app(target, platform_name=platform_name)
    if canonical is None:
        stripped = re.sub(
            r"\s+(?:app|application|window)$", "", target, flags=re.IGNORECASE
        ).strip()
        if stripped and stripped != target and stripped.lower() not in _BARE_LAUNCH_DETERMINERS:
            canonical = _is_known_or_installed_app(stripped, platform_name=platform_name)
    if canonical is None:
        return None
    return canonical, False


def _is_browser_app(app_name: str) -> bool:
    norm = (app_name or "").strip().lower()
    if not norm:
        return False
    if norm.endswith(".app") or norm.endswith(".exe"):
        norm = norm[:-4].strip()
    if norm in _BROWSER_APPS:
        return True
    if "." in norm:
        tail = norm.rsplit(".", 1)[-1]
        if tail in _BROWSER_APPS:
            return True
    return any(b in norm for b in ("safari", "chrome", "firefox", "brave", "edge", "vivaldi", "opera"))


@dataclass
class TaskProgressTracker:
    """Tracks step progress and detects stalls to escalate to deeper reasoning."""

    step_count: int = 0
    consecutive_no_change: int = 0
    consecutive_failures: int = 0
    last_verdict: Optional[VerificationVerdict] = None

    def record_step(
        self,
        *,
        success: bool,
        screen_changed: Optional[bool] = None,
        verdict: Optional[VerificationVerdict] = None,
    ) -> None:
        """Update counters after a step completes."""
        self.step_count += 1
        if success:
            self.consecutive_failures = 0
        else:
            self.consecutive_failures += 1

        if verdict is not None:
            self.last_verdict = verdict
            if screen_changed is None and verdict.method not in ("off", "none"):
                screen_changed = verdict.status == "confirmed"

        if screen_changed is True:
            self.consecutive_no_change = 0
        elif screen_changed is False:
            self.consecutive_no_change += 1

    def should_escalate_reasoning(self) -> bool:
        """Return True when repeated no-change or failure streaks warrant escalation."""
        return self.consecutive_no_change >= 2 or self.consecutive_failures >= 2

    def reset(self) -> None:
        self.step_count = 0
        self.consecutive_no_change = 0
        self.consecutive_failures = 0
        self.last_verdict = None


class InstantCommandGrammar:
    """Tier 0 (~1 ms) OS-aware zero-LLM deterministic command parser."""

    _PRESS_RE = re.compile(r"^(?:press|hit|tap)\s+(?:the\s+)?([a-z0-9_-]+)(?:\s+key)?$")
    _SCROLL_RE = re.compile(r"^scroll\s+(up|down|left|right)(?:\s+(\d+))?$")
    _OPEN_RE = re.compile(r"^(?:open|launch)\s+(.+)$", re.IGNORECASE)

    def __init__(
        self,
        *,
        platform_name: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
        repeat_window_s: float = 15.0,
    ) -> None:
        self._platform = str(platform_name or sys.platform).strip().lower()
        self.platform_name = self._platform
        self._clock = clock
        self.repeat_window_s = max(0.0, float(repeat_window_s))
        self._last_action: Optional[ComputerAction] = None
        self._last_action_ts: Optional[float] = None

    @property
    def primary_modifier(self) -> str:
        """Return ``'cmd'`` on macOS and ``'ctrl'`` on Linux/Windows."""
        return "cmd" if self.platform_name.startswith("darwin") else "ctrl"

    def _remember(self, action: ComputerAction) -> ComputerAction:
        if action.verb not in ("stop", "clear_overlay"):
            self._last_action = replace(action, metadata=dict(action.metadata))
            self._last_action_ts = float(self._clock())
        return action

    def parse(
        self,
        utterance: str,
        *,
        active_app: str = "",
    ) -> Optional[ComputerAction]:
        """Parse an instant voice/text command into a ``ComputerAction``, or None."""
        raw_trimmed = (utterance or "").strip()
        if not raw_trimmed:
            return None
        # Unwrap LocalDuplexSession mid-flight correction framing
        # ("Previous request: ...; correction: Open terminal window.") so direct
        # Tier-0 voice commands still execute instantaneously.
        m_corr = re.match(
            r"^previous\s+request:.*?;\s*correction:\s*(.+)$",
            raw_trimmed,
            re.IGNORECASE | re.DOTALL,
        )
        if m_corr:
            raw_trimmed = m_corr.group(1).strip()
            if not raw_trimmed:
                return None
        if ";" in raw_trimmed:
            return None

        cleaned = re.sub(r"[.!?]+$", "", raw_trimmed.lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return None

        # Reject multi-step composite utterances ("and", "then", ";") so they
        # escalate to the planner instead of silently dropping trailing steps.
        if _COMPOSITE_CONNECTOR_RE.search(cleaned):
            return None

        mod = self.primary_modifier

        if cleaned in {"stop", "halt", "abort", "cancel"}:
            return ComputerAction(verb="stop", metadata={"tier": "T0"})
        if cleaned in {"pause", "hold on", "wait"}:
            return self._remember(
                ComputerAction(verb="wait", duration_ms=1000, metadata={"tier": "T0"})
            )
        if cleaned in {"clear overlay", "clear overlays", "clear highlights", "hide overlay"}:
            return ComputerAction(verb="clear_overlay", metadata={"tier": "T0"})
        if cleaned in {"again", "repeat"}:
            if self._last_action is None or self._last_action_ts is None:
                return None
            elapsed = float(self._clock()) - self._last_action_ts
            if elapsed < 0.0 or elapsed > self.repeat_window_s:
                return None
            meta = dict(self._last_action.metadata)
            meta["repeated"] = True
            meta["tier"] = "T0"
            return replace(self._last_action, metadata=meta)

        if cleaned == "copy":
            return self._remember(
                ComputerAction(verb="hotkey", keys=(mod, "c"), metadata={"tier": "T0"})
            )
        if cleaned == "paste":
            return self._remember(
                ComputerAction(verb="hotkey", keys=(mod, "v"), metadata={"tier": "T0"})
            )
        if cleaned == "cut":
            return self._remember(
                ComputerAction(verb="hotkey", keys=(mod, "x"), metadata={"tier": "T0"})
            )
        if cleaned == "undo":
            return self._remember(
                ComputerAction(verb="hotkey", keys=(mod, "z"), metadata={"tier": "T0"})
            )
        if cleaned == "redo":
            return self._remember(
                ComputerAction(verb="hotkey", keys=(mod, "shift", "z"), metadata={"tier": "T0"})
            )
        if cleaned == "select all":
            return self._remember(
                ComputerAction(verb="hotkey", keys=(mod, "a"), metadata={"tier": "T0"})
            )
        if cleaned in {"page up", "pageup"}:
            return self._remember(
                ComputerAction(verb="press", key="page_up", metadata={"tier": "T0"})
            )
        if cleaned in {"page down", "pagedown"}:
            return self._remember(
                ComputerAction(verb="press", key="page_down", metadata={"tier": "T0"})
            )

        # Browser-gated T0 navigation hotkeys
        if cleaned in {
            "next tab",
            "previous tab",
            "prev tab",
            "reload",
            "refresh",
            "back",
            "go back",
            "forward",
            "go forward",
        }:
            if not _is_browser_app(active_app):
                return None
            is_mac = self.platform_name.startswith("darwin")
            if cleaned == "next tab":
                keys: Tuple[str, ...] = ("ctrl", "tab")
            elif cleaned in {"previous tab", "prev tab"}:
                keys = ("ctrl", "shift", "tab")
            elif cleaned in {"reload", "refresh"}:
                keys = (mod, "r")
            elif cleaned in {"back", "go back"}:
                keys = ("cmd", "[") if is_mac else ("alt", "left")
            else:
                keys = ("cmd", "]") if is_mac else ("alt", "right")
            return self._remember(
                ComputerAction(
                    verb="hotkey",
                    keys=keys,
                    metadata={"tier": "T0", "browser_command": cleaned},
                )
            )

        m_scroll = self._SCROLL_RE.match(cleaned)
        if m_scroll:
            direction = m_scroll.group(1)
            amount = int(m_scroll.group(2)) if m_scroll.group(2) else 300
            dx, dy = 0, 0
            if direction == "down":
                dy = -amount
            elif direction == "up":
                dy = amount
            elif direction == "left":
                dx = -amount
            elif direction == "right":
                dx = amount
            return self._remember(
                ComputerAction(
                    verb="scroll",
                    delta_x=dx,
                    delta_y=dy,
                    metadata={"tier": "T0", "direction": direction},
                )
            )

        m_press = self._PRESS_RE.match(cleaned)
        if m_press:
            raw_key = m_press.group(1)
            mapped = _KEY_ALIASES.get(raw_key, raw_key)
            return self._remember(
                ComputerAction(verb="press", key=mapped, metadata={"tier": "T0"})
            )

        open_candidate = re.sub(r"[.!?]+$", "", raw_trimmed).strip()
        open_candidate = _POLITE_PREFIX_RE.sub("", open_candidate).strip()
        open_candidate = _POLITE_SUFFIX_RE.sub("", open_candidate).strip()
        m_open = self._OPEN_RE.match(open_candidate)
        if m_open:
            normalized = _normalize_launch_target(
                m_open.group(1), platform_name=self._platform
            )
            if normalized is not None:
                target, is_url = normalized
                return self._remember(
                    ComputerAction(
                        verb="launch",
                        text=target,
                        app_name="" if is_url else target,
                        metadata={
                            "tier": "T0",
                            "target": target,
                            "is_url": is_url,
                            "label": f"Open {target}",
                            "thought": f"Opening {target} directly via Tier-0 instant command.",
                        },
                    )
                )

        return None


def _find_a11y_node(tree: A11yTree, query: str) -> Optional[A11yNode]:
    """Depth-first lookup by exact ``ref_id`` or case-insensitive name match."""
    q = (query or "").strip().lower()
    if not q:
        return None
    stack = list(reversed(tree.nodes))
    while stack:
        node = stack.pop()
        if node.ref_id.lower() == q:
            return node
        if node.name and (node.name.lower() == q or q in node.name.lower()):
            if node.enabled and not node.secure:
                return node
        if node.children:
            stack.extend(reversed(node.children))
    return None


def _frame_hash(frame: Optional[FrameEnvelope]) -> str:
    if frame is None:
        return "no-frame"
    h = hashlib.sha256(frame.image_bytes).hexdigest()[:16]
    return f"{frame.generation_id}:{h}"


class LatencyEngine:
    """Orchestrates the 4-Tier Latency Split with mode, fence, safety, and idempotency guards.

    Invariant: ``ExecutionMode.DRY_RUN`` and ``ExecutionMode.GUIDE`` NEVER
    dispatch OS input via ``driver.execute_action``.
    """

    def __init__(
        self,
        *,
        mode: ExecutionMode | str = ExecutionMode.GUIDE,
        driver: Optional[ComputerDriverProtocol] = None,
        overlay: Optional[VisualOverlayProtocol] = None,
        grammar: Optional[InstantCommandGrammar] = None,
        motor: Optional[MotorAdapter] = None,
        decider: Optional[System1Decider] = None,
        planner_fn: Optional[
            Callable[[str, Optional[FrameEnvelope], Optional[A11yTree]], Optional[ComputerAction]]
        ] = None,
        safety: Any = None,
        frame_fence: Any = None,
        idempotency_lock: Optional[IdempotencyLock] = None,
        telemetry: Any = None,
        app_scope: Optional[Tuple[str, ...]] = None,
        actionability_gate: Any = None,
        preemption: Any = None,
        verifier: Optional[PostActionVerifier] = None,
        verify_post_action: bool = False,
        progress_tracker: Optional[TaskProgressTracker] = None,
        journal: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.mode = ExecutionMode(mode) if not isinstance(mode, ExecutionMode) else mode
        self.driver = driver
        self.overlay = overlay
        self.grammar = grammar or InstantCommandGrammar()
        self.motor = motor
        self.decider = decider
        self.planner_fn = planner_fn
        if safety is None:
            from ..safety import SafetyFirewall

            safety = SafetyFirewall()
        self.safety = safety
        self.frame_fence = frame_fence
        self.idempotency_lock = idempotency_lock or IdempotencyLock()
        self.telemetry = telemetry
        self.app_scope: Optional[Tuple[str, ...]] = tuple(app_scope) if app_scope else None
        if actionability_gate is None:
            from ..actionability import ActionabilityGate

            actionability_gate = ActionabilityGate()
        self.actionability_gate = actionability_gate
        self.preemption = preemption
        self.verify_post_action = bool(verify_post_action)
        if verifier is None and self.verify_post_action:
            verifier = PostActionVerifier(
                policy="os_then_decider" if self.decider is not None else "os_roi",
                decider=self.decider,
            )
        self.verifier = verifier
        self.progress_tracker = progress_tracker or TaskProgressTracker()
        self.journal = journal
        self._clock = clock
        self._last_resolved_node: Optional[A11yNode] = None
        self._last_screen_changed: bool = False

    def _active_app_name(self, a11y_tree: Optional[A11yTree] = None) -> str:
        if a11y_tree is not None and a11y_tree.app_name:
            return a11y_tree.app_name
        if self.driver is not None:
            try:
                _, app_name = self.driver.frontmost_app()
                if app_name:
                    return app_name
            except Exception as exc:
                logger.debug("frontmost_app lookup failed while resolving T0 grammar: %s", exc)
        return ""

    def resolve_action(
        self,
        instruction: str,
        *,
        frame: Optional[FrameEnvelope] = None,
        a11y_tree: Optional[A11yTree] = None,
        target_ref: Optional[str] = None,
    ) -> Tuple[Optional[ComputerAction], str]:
        """Resolve an instruction through T0 -> T1 -> T2 -> T3 and return ``(action, tier)``."""
        self._last_resolved_node = None
        active_app = self._active_app_name(a11y_tree)
        try:
            t0_action = self.grammar.parse(instruction, active_app=active_app)
        except TypeError:
            t0_action = self.grammar.parse(instruction)
        if t0_action is not None:
            return t0_action, "T0"

        if a11y_tree is not None:
            lookup = target_ref or instruction
            node = _find_a11y_node(a11y_tree, lookup)
            if node is None and instruction.lower().startswith("click "):
                node = _find_a11y_node(a11y_tree, instruction[6:].strip())
            if node is not None:
                self._last_resolved_node = node
                point = node.bounds.center() if node.bounds is not None else None
                frame_disp = (
                    (frame.display_id or (frame.geometry.display_id if frame.geometry is not None else None))
                    if frame is not None
                    else None
                )
                return (
                    ComputerAction(
                        verb="click",
                        point=point,
                        target_ref=node.ref_id,
                        target_pid=node.pid or a11y_tree.pid,
                        app_name=a11y_tree.app_name,
                        generation_id=frame.generation_id if frame is not None else None,
                        display_id=frame_disp or None,
                        metadata={
                            "tier": "T1_a11y",
                            "node_name": node.name,
                            "target_label": node.name,
                        },
                    ),
                    "T1",
                )

        if self.motor is not None and frame is not None:
            pred = self.motor.locate(instruction, frame)
            if pred.found and pred.point is not None:
                frame_disp = frame.display_id or (
                    frame.geometry.display_id if frame.geometry is not None else None
                )
                return (
                    ComputerAction(
                        verb="click",
                        point=pred.point,
                        generation_id=frame.generation_id,
                        display_id=frame_disp or None,
                        metadata={
                            "tier": "T1_motor",
                            "confidence": pred.confidence,
                        },
                    ),
                    "T1",
                )

        if self.decider is not None and getattr(self.decider, "_predict_fn", None) is not None:
            decision = self.decider.decide(instruction)
            if decision.fail_closed:
                return (
                    ComputerAction(
                        verb="confirm",
                        text=instruction,
                        metadata={"tier": "T2", "fail_closed": True},
                    ),
                    "T2",
                )
            if decision.symbol in {"stop", "wait", "confirm"}:
                return (
                    ComputerAction(
                        verb=decision.symbol,
                        text=instruction,
                        metadata={"tier": "T2", "probability": decision.probability},
                    ),
                    "T2",
                )

        if self.planner_fn is not None:
            planned = self.planner_fn(instruction, frame, a11y_tree)
            if planned is not None:
                if planned.generation_id is None and frame is not None:
                    planned.generation_id = frame.generation_id
                if getattr(planned, "display_id", None) is None:
                    meta_disp = (
                        planned.metadata.get("display_id")
                        if isinstance(planned.metadata, dict)
                        else None
                    )
                    if meta_disp is not None and str(meta_disp).strip():
                        planned.display_id = str(meta_disp)
                    elif frame is not None:
                        frame_disp = frame.display_id or (
                            frame.geometry.display_id if frame.geometry is not None else None
                        )
                        if frame_disp:
                            planned.display_id = frame_disp
                planned.metadata.setdefault("tier", "T3")
                return planned, "T3"

        return None, "NONE"

    def _record_telemetry(
        self,
        *,
        tier: str,
        latency_ms: float,
        result: ActionResult,
        action: ComputerAction,
    ) -> None:
        if self.journal is not None:
            rec_fn = getattr(self.journal, "record_event", None)
            if callable(rec_fn):
                try:
                    rec_fn(
                        "action",
                        {
                            "action_id": result.action_id,
                            "tier": tier,
                            "mode": self.mode.value,
                            "verb": action.verb,
                            "text": action.text,
                            "key": action.key,
                            "keys": list(action.keys),
                            "target_ref": action.target_ref,
                            "app_name": action.app_name,
                            "success": result.success,
                            "delivered_via": result.delivered_via,
                            "blocked_reason": result.blocked_reason,
                            "stale_fence": result.stale_fence,
                            "latency_ms": round(latency_ms, 3),
                            "verification": result.metadata.get("verification"),
                            "confirmed": result.metadata.get("confirmed"),
                        },
                    )
                except Exception as exc:
                    logger.debug("Journal record_event failed: %s", exc)

        if self.telemetry is None:
            return
        if result.stale_fence:
            drop_fn = getattr(self.telemetry, "record_stale_fence_drop", None)
            if callable(drop_fn):
                try:
                    drop_fn(received=action.generation_id)
                except Exception as exc:
                    logger.debug("Telemetry record_stale_fence_drop failed: %s", exc)
        ttfa_fn = getattr(self.telemetry, "record_ttfa_ms", None)
        if callable(ttfa_fn):
            try:
                ttfa_fn(latency_ms)
            except Exception as exc:
                logger.debug("Telemetry record_ttfa_ms failed: %s", exc)
        for method_name in ("record_action", "record", "record_step"):
            fn = getattr(self.telemetry, method_name, None)
            if callable(fn):
                try:
                    fn(
                        tier=tier,
                        mode=self.mode.value,
                        verb=action.verb,
                        latency_ms=latency_ms,
                        success=result.success,
                        delivered_via=result.delivered_via,
                        blocked_reason=result.blocked_reason,
                        stale_fence=result.stale_fence,
                    )
                except TypeError:
                    try:
                        fn(
                            {
                                "tier": tier,
                                "mode": self.mode.value,
                                "verb": action.verb,
                                "latency_ms": latency_ms,
                                "success": result.success,
                                "delivered_via": result.delivered_via,
                                "blocked_reason": result.blocked_reason,
                                "stale_fence": result.stale_fence,
                            }
                        )
                    except Exception as exc:
                        logger.debug("Telemetry %s(dict) failed: %s", method_name, exc)
                except Exception as exc:
                    logger.debug("Telemetry %s failed: %s", method_name, exc)
                return

    def _check_preemption(self, frame: Optional[FrameEnvelope]) -> Optional[ActionResult]:
        if self.preemption is None:
            return None
        is_preempted = bool(getattr(self.preemption, "is_preempted", False))
        if not is_preempted:
            ic = getattr(self.preemption, "interrupt_controller", None)
            if ic is not None and (
                bool(getattr(ic, "is_requested", False))
                or bool(getattr(ic, "is_interrupted", False))
            ):
                is_preempted = True
        if is_preempted:
            reason = str(getattr(self.preemption, "last_reason", "") or "human_preemption")
            return ActionResult(
                success=False,
                blocked_reason=f"preempted:{reason}",
                message=f"Rejected: session preempted ({reason})",
                metadata={"preempted": True, "preemption_reason": reason},
            )
        if frame is not None:
            stale_fn = getattr(self.preemption, "is_stale_context", None)
            if callable(stale_fn):
                try:
                    if stale_fn(frame.capture_ntp_ms):
                        return ActionResult(
                            success=False,
                            stale_fence=True,
                            blocked_reason="stale_context_preempted",
                            message="Frame predates human preemption event",
                            metadata={"preempted": True},
                        )
                except Exception as exc:
                    logger.debug("preemption.is_stale_context failed: %s", exc)
            else:
                last_ntp = getattr(self.preemption, "last_interrupt_ntp_ms", None) or getattr(
                    self.preemption, "last_preempt_ntp_ms", None
                )
                if isinstance(last_ntp, (int, float)) and last_ntp > 0 and frame.capture_ntp_ms < last_ntp:
                    return ActionResult(
                        success=False,
                        stale_fence=True,
                        blocked_reason="stale_context_preempted",
                        message="Frame predates human preemption timestamp",
                        metadata={"preempted": True},
                    )
        return None

    def _check_frame_fence(
        self,
        action: ComputerAction,
        frame: Optional[FrameEnvelope],
    ) -> Optional[ActionResult]:
        if self.frame_fence is None:
            return None
        gen_id = (
            action.generation_id
            if action.generation_id is not None
            else (frame.generation_id if frame is not None else None)
        )
        if gen_id is None:
            return None
        for checker_name in ("validate", "check", "assert_fresh", "is_fresh"):
            checker = getattr(self.frame_fence, checker_name, None)
            if callable(checker):
                try:
                    verdict = checker(gen_id)
                except Exception as exc:
                    return ActionResult(
                        success=False,
                        stale_fence=True,
                        blocked_reason=f"stale_display_frame:{exc}",
                        message=str(exc),
                    )
                if verdict is False:
                    return ActionResult(
                        success=False,
                        stale_fence=True,
                        blocked_reason="stale_display_frame",
                        message=f"Stale display generation {gen_id}",
                    )
                return None
        return None

    @staticmethod
    def _resolve_action_display_id(
        action: ComputerAction,
        frame: Optional[FrameEnvelope] = None,
    ) -> Optional[str]:
        did = getattr(action, "display_id", None)
        if not did and isinstance(action.metadata, dict):
            did = action.metadata.get("display_id")
        if not did and frame is not None:
            did = frame.display_id or (
                frame.geometry.display_id if frame.geometry is not None else None
            )
        return str(did) if did is not None and str(did).strip() else None

    @staticmethod
    def _call_with_optional_display_id(
        fn: Callable[..., Any],
        *args: Any,
        display_id: Optional[str] = None,
        **kwargs: Any,
    ) -> Any:
        if display_id is None:
            return fn(*args, **kwargs)
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            accepts_kw = "display_id" in params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_kw = False
        if accepts_kw:
            return fn(*args, display_id=display_id, **kwargs)
        return fn(*args, **kwargs)

    def _query_window_at(
        self,
        point: Any,
        *,
        display_id: Optional[str] = None,
    ) -> Tuple[Optional[int], str]:
        if self.driver is None:
            return (None, "")
        if display_id is None:
            return self.driver.window_at(point)
        try:
            return self.driver.window_at(point, display_id=display_id)
        except TypeError as exc:
            try:
                sig = inspect.signature(self.driver.window_at)
                params = sig.parameters
                accepts_kw = "display_id" in params or any(
                    p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                accepts_kw = False
            if accepts_kw:
                raise exc
            return self.driver.window_at(point)

    def _recheck_confirmation_drift(
        self,
        action: ComputerAction,
        *,
        before_frame: Optional[FrameEnvelope],
        pre_frontmost: str,
        pre_window_at: str,
        pre_gen_id: Optional[int],
    ) -> Optional[str]:
        """Detect TOCTOU window/focus/pixel/generation drift while a ConfirmPill was open."""
        post_frontmost = pre_frontmost
        post_window_at = pre_window_at
        post_secure = False
        post_gen_id = pre_gen_id
        post_frame: Optional[FrameEnvelope] = None
        action_display_id = self._resolve_action_display_id(action, before_frame)

        if self.driver is not None:
            try:
                _, fm = self.driver.frontmost_app()
                post_frontmost = fm or ""
            except Exception as exc:
                logger.warning("TOCTOU drift check frontmost_app failed: %s", exc)
                return "frontmost_probe_failed"
            if action.point is not None:
                try:
                    _, win = self._query_window_at(action.point, display_id=action_display_id)
                    post_window_at = win or ""
                except Exception as exc:
                    logger.warning("TOCTOU drift check window_at failed: %s", exc)
                    return "window_probe_failed"
            try:
                post_secure = bool(self.driver.is_secure_input_active())
            except Exception as exc:
                logger.warning("TOCTOU drift check secure_input failed; failing closed: %s", exc)
                return "secure_input_probe_failed"
            if before_frame is not None:
                try:
                    post_frame = self.driver.capture_frame(
                        display_id=before_frame.display_id or None,
                        app_scope=self.app_scope,
                    )
                except Exception as exc:
                    logger.debug("TOCTOU drift check capture_frame skipped: %s", exc)

        if self.frame_fence is not None and hasattr(self.frame_fence, "current_generation"):
            post_gen_id = self.frame_fence.current_generation

        if post_secure:
            return "secure_input_became_active"

        if pre_gen_id is not None and post_gen_id is not None and pre_gen_id != post_gen_id:
            return f"generation_changed:{pre_gen_id}->{post_gen_id}"

        if pre_window_at and post_window_at and pre_window_at.lower() != post_window_at.lower():
            return f"target_window_changed:{pre_window_at}->{post_window_at}"

        # Delegate active-app + pixel drift check to safety.recheck_confirmation_drift.
        try:
            from .. import safety as safety_mod

            recheck_fn = getattr(safety_mod, "recheck_confirmation_drift", None)
            if callable(recheck_fn):
                recheck_kwargs: Dict[str, Any] = {
                    "before_app": pre_frontmost,
                    "after_app": post_frontmost,
                }
                if action.point is not None:
                    recheck_kwargs["anchor_norm"] = action.point
                safe, reason = recheck_fn(
                    before_frame if post_frame is not None else None,
                    post_frame,
                    **recheck_kwargs,
                )
                if not safe:
                    return str(reason or "toctou_drift")
                return None
        except Exception as exc:
            logger.debug("safety.recheck_confirmation_drift delegate skipped: %s", exc)

        if pre_frontmost and post_frontmost and pre_frontmost.lower() != post_frontmost.lower():
            return f"frontmost_changed:{pre_frontmost}->{post_frontmost}"
        return None

    def _run_confirmation_pill(
        self,
        action: ComputerAction,
        *,
        action_id: str,
        reason: str,
        risk_level: str,
        frontmost_app: str,
        target_window_app: str,
        frame: Optional[FrameEnvelope],
    ) -> Optional[ActionResult]:
        """Prompt overlay confirmation under ``confirm_pill_freeze()`` + TOCTOU drift check."""
        if self.overlay is None or not callable(getattr(self.overlay, "request_confirmation", None)):
            return ActionResult(
                success=False,
                action_id=action_id,
                blocked_reason=reason or "confirmation_required",
                message=reason or "Confirmation required by SafetyFirewall",
                metadata={"requires_confirmation": True},
            )

        pre_gen_id = (
            self.frame_fence.current_generation
            if (self.frame_fence is not None and hasattr(self.frame_fence, "current_generation"))
            else (frame.generation_id if frame is not None else action.generation_id)
        )
        resolved_app = (
            action.app_name
            if (action.verb == "launch" and action.app_name)
            else (frontmost_app or action.app_name or "")
        )
        resolved_display_id = self._resolve_action_display_id(action, frame)
        req = ConfirmPillRequest(
            request_id=f"confirm-{action_id}",
            action=action,
            reason=reason or "confirmation_required",
            risk_level=risk_level or "high",
            anchor=action.point,
            app_name=resolved_app,
            display_id=resolved_display_id,
        )

        freeze_cm = getattr(self.safety, "confirm_pill_freeze", None)
        if callable(freeze_cm):
            with freeze_cm():
                pill_res = self.overlay.request_confirmation(req)
        else:
            pill_res = self.overlay.request_confirmation(req)

        if getattr(pill_res, "approved", False) is not True:
            timed_out = bool(getattr(pill_res, "timed_out", False))
            pill_reason = str(getattr(pill_res, "reason", "") or "")
            return ActionResult(
                success=False,
                action_id=action_id,
                blocked_reason="confirmation_timed_out" if timed_out else "confirmation_denied",
                message=pill_reason or ("Confirmation timed out" if timed_out else "Confirmation denied"),
                metadata={
                    "requires_confirmation": True,
                    "confirmed": False,
                    "timed_out": timed_out,
                },
            )

        # Immediately recheck preemption/cancellation after confirmation approval returns.
        post_confirm_preempted = self._check_preemption(frame)
        if post_confirm_preempted is not None:
            post_confirm_preempted.action_id = action_id
            return post_confirm_preempted

        drift = self._recheck_confirmation_drift(
            action,
            before_frame=frame,
            pre_frontmost=frontmost_app,
            pre_window_at=target_window_app,
            pre_gen_id=pre_gen_id,
        )
        if drift is not None:
            return ActionResult(
                success=False,
                action_id=action_id,
                blocked_reason=f"confirmation_drift:{drift}",
                message=f"Aborted after confirmation due to TOCTOU drift: {drift}",
                metadata={"confirmation_drift": True, "drift_reason": drift},
            )

        post_drift_preempted = self._check_preemption(frame)
        if post_drift_preempted is not None:
            post_drift_preempted.action_id = action_id
            return post_drift_preempted

        action.metadata["confirmed"] = True
        return None

    def _check_safety(
        self,
        action: ComputerAction,
        frame: Optional[FrameEnvelope],
        *,
        action_id: str,
        target_node: Optional[A11yNode] = None,
    ) -> Tuple[Optional[ActionResult], str, str]:
        frontmost_app = action.app_name or ""
        target_window_app = action.app_name or ""
        is_secure_input = False
        window_unknown = False
        if self.driver is not None:
            try:
                _, fm_app = self.driver.frontmost_app()
                if fm_app:
                    frontmost_app = fm_app
            except Exception as exc:
                logger.warning("driver.frontmost_app() failed during safety check: %s", exc)
            if action.point is not None:
                window_unknown = True
                try:
                    action_display_id = self._resolve_action_display_id(action, frame)
                    _, win_app = self._query_window_at(
                        action.point, display_id=action_display_id
                    )
                    if win_app:
                        target_window_app = win_app
                        window_unknown = getattr(self.driver, "window_at_is_guess", False) is True
                except Exception as exc:
                    logger.warning("driver.window_at() failed during safety check: %s", exc)
            try:
                is_secure_input = bool(self.driver.is_secure_input_active())
            except Exception as exc:
                logger.warning(
                    "driver.is_secure_input_active() failed; failing closed: %s", exc
                )
                is_secure_input = True

        if self.safety is None:
            return None, frontmost_app, target_window_app
        checker = getattr(self.safety, "evaluate", None) or getattr(self.safety, "check", None)
        if not callable(checker):
            return None, frontmost_app, target_window_app

        # DRY_RUN and GUIDE never dispatch OS HID input (handled below before driver);
        # REVIEW handles its own mutating-verb confirmation escalation below.
        eval_mode = (
            "assist"
            if self.mode in (ExecutionMode.DRY_RUN, ExecutionMode.GUIDE, ExecutionMode.REVIEW)
            else self.mode.value
        )
        try:
            verdict = checker(
                action,
                frontmost_app=frontmost_app,
                target_window_app=target_window_app,
                app_scope=self.app_scope,
                mode=eval_mode,
                is_secure_input=is_secure_input,
                screen_changed=self._last_screen_changed,
                node=target_node,
            )
        except TypeError:
            try:
                verdict = checker(
                    action,
                    frontmost_app=frontmost_app,
                    target_window_app=target_window_app,
                    app_scope=self.app_scope,
                    mode=eval_mode,
                    is_secure_input=is_secure_input,
                )
            except TypeError:
                try:
                    verdict = checker(action)
                except TypeError:
                    verdict = checker(action, frame)

        if verdict is False:
            return (
                ActionResult(
                    success=False,
                    action_id=action_id,
                    blocked_reason="safety_blocked",
                    message="Blocked by SafetyFirewall",
                ),
                frontmost_app,
                target_window_app,
            )
        allowed = getattr(verdict, "allowed", None)
        decision = str(getattr(verdict, "decision", "")).lower()
        reason = str(getattr(verdict, "reason", ""))
        risk_level = str(getattr(verdict, "risk_level", "high"))

        if allowed is False or decision in {"deny", "block", "blocked"}:
            return (
                ActionResult(
                    success=False,
                    action_id=action_id,
                    blocked_reason=reason or "safety_blocked",
                    message=reason or "Blocked by SafetyFirewall",
                ),
                frontmost_app,
                target_window_app,
            )

        # REVIEW mode: auto-allows read-only verbs, requires confirmation on all mutating verbs.
        verb_low = (action.verb or "").strip().lower()
        if (
            self.mode is ExecutionMode.REVIEW
            and decision not in {"confirm", "require_confirmation"}
            and verb_low not in _READ_ONLY_VERBS
        ):
            decision = "confirm"
            reason = f"review_mode_mutation:{verb_low}"
            risk_level = "medium"

        # Nobody could say which window is under the pointer (Wayland never can),
        # so ``app_scope`` rests on the app that the model named: ask the user.
        if (
            self.app_scope and window_unknown and verb_low in _PHYSICAL_POINT_VERBS
            and decision not in {"confirm", "require_confirmation"}
        ):
            decision = "confirm"
            reason = "app_scope_unknown_window"
            risk_level = "medium"

        if decision in {"confirm", "require_confirmation"}:
            # GUIDE and DRY_RUN never dispatch OS input; skip Stage-5 ConfirmPill
            # prompts while keeping Stage-1/2 hard deny blocks above intact.
            if self.mode in (ExecutionMode.GUIDE, ExecutionMode.DRY_RUN):
                return None, frontmost_app, target_window_app
            pill_blocked = self._run_confirmation_pill(
                action,
                action_id=action_id,
                reason=reason,
                risk_level=risk_level,
                frontmost_app=frontmost_app,
                target_window_app=target_window_app,
                frame=frame,
            )
            return pill_blocked, frontmost_app, target_window_app

        return None, frontmost_app, target_window_app

    def _check_actionability(
        self,
        action: ComputerAction,
        *,
        action_id: str,
        target_node: Optional[A11yNode],
        frontmost_app: str,
        frame: Optional[FrameEnvelope] = None,
        delivery: str = "auto",
    ) -> Optional[ActionResult]:
        if self.actionability_gate is None:
            return None
        if self.mode in (ExecutionMode.DRY_RUN, ExecutionMode.GUIDE):
            return None
        if target_node is None or target_node.bounds is None:
            return None
        verb_low = (action.verb or "").strip().lower()
        if verb_low in _READ_ONLY_VERBS:
            return None

        eff_delivery = str(action.metadata.get("delivery", delivery) or "auto").strip().lower()
        is_physical = eff_delivery == "physical" or (
            eff_delivery == "auto" and action.target_ref is None
        )
        if not is_physical:
            return None

        eval_mode = "assist" if self.mode is ExecutionMode.REVIEW else self.mode.value
        fg_ok, fg_reason = self.actionability_gate.check_foreground(
            action,
            eval_mode,
            frontmost_app,
            self.app_scope,
        )
        if not fg_ok:
            return ActionResult(
                success=False,
                action_id=action_id,
                blocked_reason=fg_reason or "foreground_mismatch",
                message=f"Actionability foreground check failed: {fg_reason}",
            )

        if self.driver is None:
            return None

        from ..safety import matches_app_name

        expected_app = action.app_name or frontmost_app
        action_display_id = self._resolve_action_display_id(action, frame)

        def _hit_tester(pt: Any) -> bool:
            try:
                _, win_app = self._query_window_at(pt, display_id=action_display_id)
            except Exception as exc:
                logger.warning("window_at failed during 5-point hit-test: %s", exc)
                return False
            if not expected_app:
                return True
            return matches_app_name(win_app, expected_app)

        def _occluder_lookup(pt: Any) -> Optional[str]:
            try:
                _, win_app = self._query_window_at(pt, display_id=action_display_id)
                return win_app or None
            except Exception as exc:
                logger.debug("occluder_lookup failed: %s", exc)
                return None

        verdict = self.actionability_gate.evaluate_node(
            target_node,
            hit_tester=_hit_tester,
            occluder_lookup=_occluder_lookup,
        )
        if not verdict.actionable:
            return ActionResult(
                success=False,
                action_id=action_id,
                blocked_reason=verdict.reason or "occluded",
                message=(
                    f"Target blocked by ActionabilityGate ({verdict.reason}"
                    + (f": {verdict.occluder}" if verdict.occluder else "")
                    + ")"
                ),
                metadata={"occluder": verdict.occluder},
            )
        if verdict.target_point is not None:
            action.point = verdict.target_point
        return None

    def _run_post_action_verification(
        self,
        action: ComputerAction,
        result: ActionResult,
        *,
        before_frame: Optional[FrameEnvelope],
        before_a11y: Optional[A11yTree],
        before_app: str,
        label: str,
    ) -> None:
        if not result.success:
            self.progress_tracker.record_step(success=False, screen_changed=False)
            return

        if not self.verify_post_action or self.verifier is None or self.driver is None:
            self.progress_tracker.record_step(success=True)
            return

        after_frame: Optional[FrameEnvelope] = None
        after_a11y: Optional[A11yTree] = None
        after_app = before_app
        verify_display_id = self._resolve_action_display_id(action, before_frame)
        try:
            _, after_app = self.driver.frontmost_app()
        except Exception as exc:
            logger.debug("Post-action frontmost_app failed: %s", exc)
        try:
            after_frame = self._call_with_optional_display_id(
                self.driver.capture_frame,
                display_id=verify_display_id,
            )
        except Exception as exc:
            logger.debug("Post-action capture_frame failed: %s", exc)
        try:
            after_a11y = self._call_with_optional_display_id(
                self.driver.snapshot_a11y,
                display_id=verify_display_id,
                redact_secrets=True,
            )
        except Exception as exc:
            logger.debug("Post-action snapshot_a11y failed: %s", exc)

        verdict = self.verifier.verify(
            action,
            before_frame=before_frame,
            after_frame=after_frame,
            before_a11y=before_a11y,
            after_a11y=after_a11y,
            before_app=before_app,
            after_app=after_app,
            instruction=label,
        )
        result.metadata["verification"] = {
            "status": verdict.status,
            "method": verdict.method,
            "detail": verdict.detail,
            "confidence": verdict.confidence,
        }
        screen_changed = verdict.status == "confirmed"
        self._last_screen_changed = screen_changed
        self.progress_tracker.record_step(
            success=True,
            screen_changed=screen_changed,
            verdict=verdict,
        )

        # Feed state-aware RepeatGuard when verified screen change occurred.
        rg = getattr(self.safety, "repeat_guard", None)
        if rg is not None:
            notify = getattr(rg, "record_screen_change", None) or getattr(
                rg, "on_screen_change", None
            )
            if callable(notify):
                try:
                    notify(screen_changed)
                except Exception as exc:
                    logger.debug("RepeatGuard screen_change callback failed: %s", exc)
            elif screen_changed and callable(getattr(rg, "reset", None)):
                rg.reset()

    def execute_action(
        self,
        action: ComputerAction,
        *,
        frame: Optional[FrameEnvelope] = None,
        a11y_tree: Optional[A11yTree] = None,
        target_node: Optional[A11yNode] = None,
        delivery: str = "auto",
        elapsed_credit_ms: Optional[float] = None,
        tier: str = "DIRECT",
        label: str = "",
    ) -> ActionResult:
        """Execute ``action`` subject to preemption, fence, safety, actionability, and idempotency guards."""
        t0 = time.perf_counter()
        action_id = f"act-{uuid.uuid4().hex[:10]}"

        preempted = self._check_preemption(frame)
        if preempted is not None:
            preempted.action_id = action_id
            self.progress_tracker.record_step(success=False, screen_changed=False)
            self._record_telemetry(
                tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                result=preempted,
                action=action,
            )
            return preempted

        stale = self._check_frame_fence(action, frame)
        if stale is not None:
            stale.action_id = action_id
            self.progress_tracker.record_step(success=False, screen_changed=False)
            self._record_telemetry(
                tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                result=stale,
                action=action,
            )
            return stale

        blocked, frontmost_app, _ = self._check_safety(
            action,
            frame,
            action_id=action_id,
            target_node=target_node,
        )
        if blocked is not None:
            blocked.action_id = action_id
            self.progress_tracker.record_step(success=False, screen_changed=False)
            self._record_telemetry(
                tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                result=blocked,
                action=action,
            )
            return blocked

        act_blocked = self._check_actionability(
            action,
            action_id=action_id,
            target_node=target_node,
            frontmost_app=frontmost_app,
            frame=frame,
            delivery=delivery,
        )
        if act_blocked is not None:
            self.progress_tracker.record_step(success=False, screen_changed=False)
            self._record_telemetry(
                tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                result=act_blocked,
                action=action,
            )
            return act_blocked

        fhash = _frame_hash(frame)
        if not self.idempotency_lock.try_acquire(action, fhash):
            res = ActionResult(
                success=False,
                action_id=action_id,
                blocked_reason="duplicate_action_same_frame",
                message="Skipped duplicate action on unchanged frame",
                metadata={"tier": tier, "frame_hash": fhash},
            )
            self.progress_tracker.record_step(success=False, screen_changed=False)
            self._record_telemetry(
                tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                result=res,
                action=action,
            )
            return res

        # Handle clear_overlay T0 command directly without touching OS HID.
        if (action.verb or "").strip().lower() == "clear_overlay":
            if self.overlay is not None:
                self.overlay.clear()
            res = ActionResult(
                success=True,
                action_id=action_id,
                delivered_via="overlay_clear",
                message="Overlay cleared",
                metadata={"tier": tier, "mode": self.mode.value},
            )
            self.progress_tracker.record_step(success=True)
            self._record_telemetry(
                tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                result=res,
                action=action,
            )
            return res

        # Deduct elapsed_credit on wait actions so LLM/preflight latency isn't double-waited.
        if (action.verb or "").strip().lower() == "wait" and action.duration_ms > 0:
            if elapsed_credit_ms is not None:
                credit = max(0.0, float(elapsed_credit_ms))
            elif "elapsed_credit_ms" in action.metadata:
                credit = max(0.0, float(action.metadata["elapsed_credit_ms"]))
            else:
                credit = max(0.0, (time.perf_counter() - t0) * 1000.0)
            effective_ms = max(0, int(round(action.duration_ms - credit)))
            action.metadata["requested_wait_ms"] = action.duration_ms
            action.metadata["elapsed_credit_ms"] = round(credit, 3)
            action.metadata["effective_wait_ms"] = effective_ms
            action.duration_ms = effective_ms

        if self.mode is ExecutionMode.DRY_RUN:
            res = ActionResult(
                success=True,
                action_id=action_id,
                delivered_via="dry_run",
                message=f"[dry-run] {action.verb}",
                metadata={"tier": tier, "mode": self.mode.value},
            )
            self.progress_tracker.record_step(success=True)
            self._record_telemetry(
                tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                result=res,
                action=action,
            )
            return res

        if self.mode is ExecutionMode.GUIDE:
            annotation = OverlayAnnotation(
                annotation_id=f"guide-{action_id}",
                kind="pulse" if action.point is not None else "caption",
                point=action.point,
                end_point=action.end_point,
                label=label
                or f"{action.verb} {action.text or action.key or action.target_ref or ''}".strip(),
            )
            guide_display_id = self._resolve_action_display_id(action, frame)
            if self.overlay is not None:
                self._call_with_optional_display_id(
                    self.overlay.show_annotation,
                    annotation,
                    display_id=guide_display_id,
                )
            res = ActionResult(
                success=True,
                action_id=action_id,
                delivered_via="overlay_guide",
                message=f"[guide] {annotation.label}",
                metadata={
                    "tier": tier,
                    "mode": self.mode.value,
                    "annotation_id": annotation.annotation_id,
                },
            )
            self.progress_tracker.record_step(success=True)
            self._record_telemetry(
                tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                result=res,
                action=action,
            )
            return res

        if self.driver is None:
            res = ActionResult(
                success=False,
                action_id=action_id,
                blocked_reason="no_driver",
                message="No ComputerDriverProtocol configured for input dispatch",
                metadata={"tier": tier, "mode": self.mode.value},
            )
            self.progress_tracker.record_step(success=False, screen_changed=False)
            self._record_telemetry(
                tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                result=res,
                action=action,
            )
            return res

        pre_dispatch_preempted = self._check_preemption(frame)
        if pre_dispatch_preempted is not None:
            pre_dispatch_preempted.action_id = action_id
            self.progress_tracker.record_step(success=False, screen_changed=False)
            self._record_telemetry(
                tier=tier,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                result=pre_dispatch_preempted,
                action=action,
            )
            return pre_dispatch_preempted

        if self.mode is ExecutionMode.BACKGROUND:
            action.metadata["background"] = True

        resolved_display_id = self._resolve_action_display_id(action, frame)
        if resolved_display_id is not None and getattr(action, "display_id", None) is None:
            action.display_id = resolved_display_id

        res = self.driver.execute_action(action)
        if not res.action_id:
            res.action_id = action_id
        res.metadata.setdefault("tier", tier)
        res.metadata.setdefault("mode", self.mode.value)
        if action.metadata.get("confirmed"):
            res.metadata["confirmed"] = True

        self._run_post_action_verification(
            action,
            res,
            before_frame=frame,
            before_a11y=a11y_tree,
            before_app=frontmost_app,
            label=label,
        )

        self._record_telemetry(
            tier=tier,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            result=res,
            action=action,
        )
        return res

    def run_instruction(
        self,
        instruction: str,
        *,
        frame: Optional[FrameEnvelope] = None,
        a11y_tree: Optional[A11yTree] = None,
        target_ref: Optional[str] = None,
    ) -> ActionResult:
        """Resolve an instruction across tiers T0..T3 and execute it."""
        action, tier = self.resolve_action(
            instruction,
            frame=frame,
            a11y_tree=a11y_tree,
            target_ref=target_ref,
        )
        if action is None:
            return ActionResult(
                success=False,
                blocked_reason="unresolved_instruction",
                message=f"No tier could resolve instruction: {instruction!r}",
                metadata={"tier": tier},
            )
        return self.execute_action(
            action,
            frame=frame,
            a11y_tree=a11y_tree,
            target_node=self._last_resolved_node,
            tier=tier,
            label=instruction,
        )


__all__ = [
    "ExecutionMode",
    "TaskProgressTracker",
    "InstantCommandGrammar",
    "LatencyEngine",
]
