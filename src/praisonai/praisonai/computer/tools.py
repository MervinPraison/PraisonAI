"""Python Agent toolpack (``ComputerTools``) and YAML config factory."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from praisonaiagents.computer.protocols import (
    A11yTree,
    ComputerAction,
    ComputerDriverProtocol,
    FrameEnvelope,
    NormPoint,
    NormRect,
    OverlayAnnotation,
    VisualOverlayProtocol,
)

from .engine.latency import ExecutionMode, LatencyEngine
from .engine.router import BatchStep, HybridExecutionRouter
from .realtime.streaming_vlm import parse_action_line

logger = logging.getLogger(__name__)

TupleOrNone = Optional[Tuple[str, ...]]

_MODE_ALIASES: Dict[str, ExecutionMode] = {
    "act": ExecutionMode.DRIVE,
}

_CLOUD_PROVIDER_PREFIXES: Tuple[str, ...] = (
    "openai/",
    "anthropic/",
    "gemini/",
    "google/",
    "azure/",
    "bedrock/",
    "vertex_ai/",
    "groq/",
    "mistral/",
    "cohere/",
    "together/",
    "openrouter/",
    "deepseek/",
    "xai/",
    "fireworks/",
    "perplexity/",
)

_LOCAL_OLLAMA_PREFIXES: Tuple[str, ...] = (
    "mertkayacs/",
    "qwen3-vl",
    "qwen2.5vl",
    "qwen2.5-vl",
    "gemma4",
    "gemma3",
    "minicpm-v",
    "llava",
    "moondream",
    "llama3.2-vision",
    "bakllava",
)

_RAW_3CH_MIMES = frozenset({"rgb", "raw/rgb", "image/rgb", "image/x-raw-rgb", "bgr", "raw/bgr", "image/x-raw-bgr"})
_RAW_4CH_MIMES = frozenset(
    {
        "rgba",
        "raw/rgba",
        "image/rgba",
        "image/x-raw-rgba",
        "bgra",
        "raw/bgra",
        "image/bgra",
        "image/x-raw-bgra",
    }
)


def _is_ollama_model_tag(model: Optional[str]) -> bool:
    """Return True if ``model`` identifies a local Ollama tag (with or without ``ollama/``)."""
    raw = (model or "").strip().lower()
    if not raw:
        return False
    if raw.startswith(("ollama/", "ollama_chat/")):
        return True
    if raw.startswith(_CLOUD_PROVIDER_PREFIXES):
        return False
    if ":" in raw:
        return True
    if raw.startswith(_LOCAL_OLLAMA_PREFIXES):
        return True
    return False


def _detect_raw_pixel_spec(frame: FrameEnvelope) -> Tuple[Optional[int], Optional[str]]:
    """Return ``(channels, pixel_format)`` for raw pixel frames, or ``(None, None)``."""
    mime = (frame.mime_type or "").strip().lower()
    if mime in _RAW_3CH_MIMES:
        fmt = "bgr" if "bgr" in mime else "rgb"
        return 3, fmt
    if mime in _RAW_4CH_MIMES:
        fmt = "bgra" if "bgra" in mime else "rgba"
        return 4, fmt
    if mime in ("raw", "application/octet-stream") and frame.width > 0 and frame.height > 0:
        n = len(frame.image_bytes)
        if n == frame.width * frame.height * 3:
            return 3, "rgb"
        if n == frame.width * frame.height * 4:
            return 4, "rgba"
    return None, None


def _extract_window_title(driver: Any, tree: Optional[A11yTree] = None) -> str:
    """Best-effort active window title extraction for privacy title-pattern checks."""
    for attr in ("active_window_title", "window_title", "frontmost_window_title"):
        fn = getattr(driver, attr, None)
        if callable(fn):
            try:
                title = fn()
                if isinstance(title, str) and title.strip():
                    return title.strip()
            except Exception as exc:
                logger.debug("driver.%s() failed: %s", attr, exc)
        elif isinstance(fn, str) and fn.strip():
            return fn.strip()

    if tree is not None:
        for node in tree.nodes:
            role = (node.role or "").strip().lower()
            if role in ("axwindow", "window", "frame", "dialog", "axsheet") and node.name:
                return node.name.strip()
    return ""


def _normalize_mode(mode: Union[ExecutionMode, str]) -> ExecutionMode:
    if isinstance(mode, ExecutionMode):
        return mode
    raw = str(mode or "guide").strip().lower().replace("_", "-")
    if raw in _MODE_ALIASES:
        return _MODE_ALIASES[raw]
    return ExecutionMode(raw)


def _coerce_batch_step(item: Union[BatchStep, Mapping[str, Any], str]) -> BatchStep:
    if isinstance(item, BatchStep):
        return item
    if isinstance(item, str):
        action = parse_action_line(item)
        if action is None:
            raise ValueError(f"Could not parse batch step action line: {item!r}")
        return BatchStep(action=action, description=item)
    if isinstance(item, Mapping):
        if "action" in item and isinstance(item["action"], ComputerAction):
            action = item["action"]
        elif "line" in item:
            parsed = parse_action_line(str(item["line"]))
            if parsed is None:
                raise ValueError(f"Could not parse batch step line: {item['line']!r}")
            action = parsed
        else:
            pt_raw = item.get("point")
            point = None
            if isinstance(pt_raw, NormPoint):
                point = pt_raw
            elif isinstance(pt_raw, (list, tuple)) and len(pt_raw) == 2:
                point = NormPoint(x=float(pt_raw[0]), y=float(pt_raw[1])).clamped()
            elif "x" in item and "y" in item:
                point = NormPoint(x=float(item["x"]), y=float(item["y"])).clamped()
            action_kwargs: Dict[str, Any] = {
                "verb": str(item.get("verb", "wait")),
                "point": point,
                "text": str(item.get("text", "")),
                "key": str(item.get("key", "")),
                "keys": tuple(item.get("keys") or ()),
                "delta_x": int(item.get("delta_x", 0)),
                "delta_y": int(item.get("delta_y", 0)),
                "target_ref": item.get("target_ref"),
                "app_name": str(item.get("app_name", "")),
                "duration_ms": int(item.get("duration_ms", 0)),
            }
            if item.get("display_id") is not None and "display_id" in getattr(
                ComputerAction, "__dataclass_fields__", ()
            ):
                action_kwargs["display_id"] = str(item["display_id"])
            action = ComputerAction(**action_kwargs)
        return BatchStep(
            action=action,
            wait_predicate=item.get("wait_predicate"),
            timeout_s=float(item.get("timeout_s", 5.0)),
            poll_interval_s=float(item.get("poll_interval_s", 0.05)),
            description=str(item.get("description", "")),
            readback_verify=item.get("readback_verify"),
            readback_ref=item.get("readback_ref"),
            readback_exact=bool(item.get("readback_exact", False)),
        )
    raise TypeError(f"Unsupported batch step type: {type(item).__name__}")


class ComputerTools:
    """Agent-ready computer-use tool bundle.

    Can be passed directly to ``Agent(tools=ComputerTools(mode="guide"))`` (it is
    iterable over its bound tool callables) or invoked programmatically.
    """

    def __init__(
        self,
        *,
        mode: Union[ExecutionMode, str] = ExecutionMode.GUIDE,
        driver: Optional[ComputerDriverProtocol] = None,
        overlay: Optional[VisualOverlayProtocol] = None,
        app_scope: Optional[Sequence[str]] = None,
        safety: Any = None,
        privacy: Any = None,
        frame_fence: Any = None,
        telemetry: Any = None,
        model: Optional[str] = None,
        ollama_base_url: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        local_only: bool = False,
        motor: Any = None,
        decider: Any = None,
        planner_fn: Optional[Callable[..., Any]] = None,
        latency_engine: Optional[LatencyEngine] = None,
        router: Optional[HybridExecutionRouter] = None,
        frame_gate: Any = None,
        ax_diff_engine: Any = None,
        screenshot_policy: Any = None,
        smart_screenshot: bool = False,
        preemption: Any = None,
        journal: Any = None,
        verifier: Any = None,
        verify_post_action: bool = False,
    ) -> None:
        self.mode = _normalize_mode(mode)
        self.app_scope: TupleOrNone = tuple(app_scope) if app_scope else None
        self.model: Optional[str] = model
        self.ollama_base_url: Optional[str] = ollama_base_url
        self.base_url: Optional[str] = base_url or ollama_base_url
        self.api_key: Optional[str] = api_key
        self.local_only: bool = bool(local_only)
        self.ollama_client: Any = None
        self.smart_screenshot: bool = bool(smart_screenshot)

        if driver is None:
            from .drivers import create_driver

            driver = create_driver("mock" if self.mode is ExecutionMode.DRY_RUN else "auto")
        self.driver: ComputerDriverProtocol = driver
        if overlay is None:
            bridge_mod = sys.modules.get("praisonai.computer.drivers.bridge")
            if bridge_mod is not None:
                bridge_cls = getattr(bridge_mod, "DesktopBridgeDriver", None)
                if bridge_cls is not None and isinstance(driver, bridge_cls):
                    from .drivers.bridge_overlay import DesktopBridgeOverlay

                    overlay = DesktopBridgeOverlay(driver)
        self.overlay: Optional[VisualOverlayProtocol] = overlay

        if safety is None:
            from .safety import SafetyFirewall

            safety = SafetyFirewall()
        self.safety = safety

        if privacy is None:
            from .privacy import PrivacyGuard

            privacy = PrivacyGuard()
        self.privacy = privacy

        if frame_fence is None:
            frame_fence = getattr(driver, "fence", None)
        if frame_fence is None:
            from .geometry import DisplayFrameFence

            frame_fence = DisplayFrameFence()
        self.frame_fence = frame_fence

        if telemetry is None:
            from .telemetry import ComputerTelemetry

            telemetry = ComputerTelemetry()
        self.telemetry = telemetry

        if frame_gate is None:
            from .frame_gate import FrameGate

            frame_gate = FrameGate()
        self.frame_gate = frame_gate

        if ax_diff_engine is None:
            from .perception.ax_diff import AXDiffEngine

            ax_diff_engine = AXDiffEngine()
        self.ax_diff_engine = ax_diff_engine

        if screenshot_policy is None:
            from .perception.ax_diff import ScreenshotTriggerPolicy

            screenshot_policy = ScreenshotTriggerPolicy()
        self.screenshot_policy = screenshot_policy

        if preemption is None:
            from .preemption import PreemptionController

            preemption = PreemptionController(
                release_modifiers=self.driver.release_all_modifiers,
                register_atexit=False,
            )
        self.preemption = preemption
        self.journal = journal

        resolved_planner = planner_fn
        is_ollama_target = _is_ollama_model_tag(model) or (ollama_base_url is not None)
        if resolved_planner is None and is_ollama_target:
            from .realtime.ollama_vision import (
                OllamaVisionClient,
                OllamaVisionConfig,
                resolve_ollama_base_url,
            )

            resolved_url = resolve_ollama_base_url(self.base_url)
            if self.local_only:
                from .audio.providers import _is_loopback_url

                if not _is_loopback_url(resolved_url):
                    raise PermissionError(
                        "local_only_blocked: remote OLLAMA_HOST is disallowed when local_only=True"
                    )

            self.ollama_client = OllamaVisionClient(
                OllamaVisionConfig(
                    model=model or "qwen3-vl:8b",
                    base_url=resolved_url,
                )
            )
            resolved_planner = self.ollama_client.plan_action
        elif resolved_planner is None and model:
            from .audio.providers import build_vlm_action_planner

            resolved_planner = build_vlm_action_planner(
                model=model,
                api_key=self.api_key,
                base_url=self.base_url,
                local_only=self.local_only,
            )

        self._on_bridge_stop: Optional[Callable[[Dict[str, Any]], None]] = None
        self._on_bridge_preempt: Optional[Callable[[Dict[str, Any]], None]] = None
        self._bridge_notif_handlers: List[Tuple[str, Callable[[Dict[str, Any]], None]]] = []
        register_notif = getattr(self.driver, "register_notification_handler", None)
        if callable(register_notif):
            def _on_bridge_stop(params: Dict[str, Any]) -> None:
                try:
                    self.stop_computer_session()
                except Exception as exc:
                    logger.warning("bridge emergency stop handler failed: %s", exc)

            def _on_bridge_preempt(params: Dict[str, Any]) -> None:
                try:
                    reason = str((params or {}).get("reason") or "bridge_preempt")
                    preempt_fn = getattr(self.preemption, "preempt", None)
                    if callable(preempt_fn):
                        preempt_fn(reason)
                    else:
                        self.stop_computer_session()
                except Exception as exc:
                    logger.warning("bridge preempt handler failed: %s", exc)

            self._on_bridge_stop = _on_bridge_stop
            self._on_bridge_preempt = _on_bridge_preempt
            for method, handler in (
                ("stop", _on_bridge_stop),
                ("preempt", _on_bridge_preempt),
                ("computer.emergency_stop", _on_bridge_stop),
            ):
                try:
                    register_notif(method, handler)
                    self._bridge_notif_handlers.append((method, handler))
                except Exception as exc:
                    logger.debug(
                        "bridge notification registration skipped for %s: %s",
                        method,
                        exc,
                    )

        self.engine = latency_engine or LatencyEngine(
            mode=self.mode,
            driver=self.driver,
            overlay=self.overlay,
            motor=motor,
            decider=decider,
            planner_fn=resolved_planner,
            safety=self.safety,
            frame_fence=self.frame_fence,
            telemetry=self.telemetry,
            app_scope=self.app_scope,
            preemption=self.preemption,
            verifier=verifier,
            verify_post_action=verify_post_action,
            journal=self.journal,
        )
        self.router = router or HybridExecutionRouter(latency_engine=self.engine)
        self._last_frame: Optional[FrameEnvelope] = None
        self._last_a11y: Optional[A11yTree] = None
        self._last_encoded_hash: Optional[str] = None
        self.stopped: bool = False
        self._preempt_monitor_stop: threading.Event = threading.Event()
        self._preempt_monitor_thread: Optional[threading.Thread] = None
        self._preempt_monitor_cleanup: Optional[Callable[[], Any]] = None
        self._start_preemption_monitor()

    def _is_mock_driver(self) -> bool:
        from .drivers.base import MockComputerDriver

        return isinstance(self.driver, MockComputerDriver)

    def _feed_physical_pointer(
        self,
        x: float,
        y: float,
        *,
        synthetic_tag: Any = None,
    ) -> None:
        if self.preemption is None or self.stopped:
            return
        fn = getattr(self.preemption, "on_physical_pointer", None)
        if callable(fn):
            try:
                fn(float(x), float(y), synthetic_tag=synthetic_tag)
            except TypeError:
                fn(float(x), float(y))
            return
        watch = getattr(self.preemption, "watch_movement", None)
        if callable(watch):
            try:
                watch(float(x), float(y), synthetic_tag=synthetic_tag)
            except TypeError:
                watch(float(x), float(y))
            return
        move = getattr(self.preemption, "on_physical_mouse_move", None)
        if callable(move):
            try:
                move(float(x), float(y), synthetic_tag=synthetic_tag)
            except TypeError:
                move(float(x), float(y))

    def _feed_physical_key(self, key: Any, *, synthetic_tag: Any = None) -> None:
        if self.preemption is None or self.stopped:
            return
        key_str = str(key).strip().lower()
        is_esc = key in (53, 0x1B) or key_str in {"esc", "escape", "key.esc", "\x1b"}
        if is_esc:
            on_esc = getattr(self.preemption, "on_escape", None)
            if callable(on_esc):
                try:
                    on_esc(synthetic_tag=synthetic_tag)
                except TypeError:
                    on_esc()
                return
        on_key = getattr(self.preemption, "on_physical_key", None)
        if callable(on_key):
            try:
                on_key(key, synthetic_tag=synthetic_tag)
            except TypeError:
                on_key(key)

    def _handle_driver_physical_event(self, event: Any) -> None:
        if self.stopped or self.preemption is None or event is None:
            return
        if isinstance(event, Mapping):
            syn = event.get("synthetic_tag")
            if "x" in event and "y" in event:
                self._feed_physical_pointer(event["x"], event["y"], synthetic_tag=syn)
            if "key" in event and event["key"] is not None:
                self._feed_physical_key(event["key"], synthetic_tag=syn)
            if event.get("escape"):
                self._feed_physical_key("escape", synthetic_tag=syn)
            return
        if isinstance(event, (tuple, list)) and len(event) >= 2:
            if isinstance(event[0], (int, float)) and isinstance(event[1], (int, float)):
                syn = event[2] if len(event) >= 3 else None
                self._feed_physical_pointer(event[0], event[1], synthetic_tag=syn)
                return
        syn = getattr(event, "synthetic_tag", None)
        if hasattr(event, "x") and hasattr(event, "y"):
            self._feed_physical_pointer(getattr(event, "x"), getattr(event, "y"), synthetic_tag=syn)
        if getattr(event, "key", None) is not None:
            self._feed_physical_key(getattr(event, "key"), synthetic_tag=syn)

    def _start_preemption_monitor(self, *, poll_interval_s: float = 0.05) -> bool:
        """Attach an optional physical-input monitor for live non-mock ``drive`` sessions."""
        if (
            self.mode is not ExecutionMode.DRIVE
            or self.preemption is None
            or self.stopped
            or self._is_mock_driver()
        ):
            return False
        if self._preempt_monitor_cleanup is not None or (
            self._preempt_monitor_thread is not None and self._preempt_monitor_thread.is_alive()
        ):
            return True

        # 1. Prefer driver-native physical input hook/callback if exposed.
        for hook_attr in (
            "register_physical_input_hook",
            "set_physical_input_callback",
            "start_input_monitor",
        ):
            hook_fn = getattr(self.driver, hook_attr, None)
            if callable(hook_fn):
                try:
                    handle = hook_fn(self._handle_driver_physical_event)
                    if callable(handle):
                        self._preempt_monitor_cleanup = handle
                    else:
                        stop_fn = (
                            getattr(self.driver, "unregister_physical_input_hook", None)
                            or getattr(self.driver, "stop_input_monitor", None)
                        )
                        if callable(stop_fn):
                            self._preempt_monitor_cleanup = stop_fn
                    return True
                except Exception as exc:
                    logger.debug("driver.%s() failed: %s", hook_attr, exc)

        # 2. Fall back to lightweight daemon thread polling driver pointer / Escape queries.
        pointer_fn = None
        for ptr_attr in (
            "pointer_position",
            "cursor_position",
            "mouse_position",
            "get_cursor_position",
        ):
            cand = getattr(self.driver, ptr_attr, None)
            if callable(cand):
                pointer_fn = cand
                break

        esc_fn = getattr(self.driver, "is_escape_pressed", None)
        if not callable(esc_fn):
            esc_fn = None
        keys_fn = getattr(self.driver, "poll_physical_keys", None) or getattr(
            self.driver, "held_physical_keys", None
        )
        if not callable(keys_fn):
            keys_fn = None

        if pointer_fn is None and esc_fn is None and keys_fn is None:
            return False

        self._preempt_monitor_stop.clear()
        interval = max(0.005, float(poll_interval_s))

        def _monitor_loop() -> None:
            esc_was_down = False
            while not self._preempt_monitor_stop.is_set() and not self.stopped:
                if getattr(self.preemption, "is_preempted", False):
                    break
                if pointer_fn is not None:
                    try:
                        pos = pointer_fn()
                        if isinstance(pos, (tuple, list)) and len(pos) >= 2:
                            syn = pos[2] if len(pos) >= 3 else None
                            self._feed_physical_pointer(pos[0], pos[1], synthetic_tag=syn)
                    except Exception as exc:
                        logger.debug("Preemption pointer poll failed: %s", exc)
                if esc_fn is not None:
                    try:
                        esc_down = bool(esc_fn())
                        if esc_down and not esc_was_down:
                            self._feed_physical_key("escape")
                        esc_was_down = esc_down
                    except Exception as exc:
                        logger.debug("Preemption escape poll failed: %s", exc)
                if keys_fn is not None:
                    try:
                        keys = keys_fn() or ()
                        for k in keys:
                            self._feed_physical_key(k)
                    except Exception as exc:
                        logger.debug("Preemption key poll failed: %s", exc)
                self._preempt_monitor_stop.wait(interval)

        t = threading.Thread(
            target=_monitor_loop,
            name="computer-preemption-monitor",
            daemon=True,
        )
        self._preempt_monitor_thread = t
        t.start()
        return True

    def _stop_preemption_monitor(self, timeout_s: float = 1.0) -> None:
        """Stop and join any running physical-input preemption monitor cleanly."""
        self._preempt_monitor_stop.set()
        cleanup = self._preempt_monitor_cleanup
        self._preempt_monitor_cleanup = None
        if callable(cleanup):
            try:
                cleanup()
            except Exception as exc:
                logger.debug("Preemption monitor cleanup failed: %s", exc)
        thread = self._preempt_monitor_thread
        self._preempt_monitor_thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.05, float(timeout_s)))

    def set_mode(self, mode: Union[ExecutionMode, str]) -> ExecutionMode:
        """Update execution mode and start/stop the preemption monitor accordingly."""
        new_mode = _normalize_mode(mode)
        self.mode = new_mode
        if self.engine is not None and hasattr(self.engine, "mode"):
            self.engine.mode = new_mode
        if new_mode is ExecutionMode.DRIVE:
            self._start_preemption_monitor()
        else:
            self._stop_preemption_monitor()
        return new_mode

    def close(self) -> Dict[str, Any]:
        """Alias stopping the session and any background preemption monitor."""
        return self.stop_computer_session()

    def as_tools(self) -> List[Callable[..., Any]]:
        """Return the list of 5 core callable tools for ``Agent(tools=...)``."""
        return [
            self.observe_screen,
            self.guide_highlight,
            self.perform_action,
            self.run_batched_plan,
            self.stop_computer_session,
        ]

    def get_tools(self, *, visual: bool = True) -> List[Callable[..., Any]]:
        """Return agent-ready tools, including ``observe_screen_visual`` when ``visual=True``."""
        if not visual:
            return self.as_tools()
        return [
            self.observe_screen_visual,
            self.observe_screen,
            self.guide_highlight,
            self.perform_action,
            self.run_batched_plan,
            self.stop_computer_session,
        ]

    def as_all_tools(self) -> List[Callable[..., Any]]:
        """Return the full list of callable tools including visual observation, ROI crop, and change wait."""
        return [
            *self.as_tools(),
            self.observe_screen_visual,
            self.observe_region,
            self.wait_for_change,
        ]

    def __iter__(self) -> Iterator[Callable[..., Any]]:
        return iter(self.as_tools())

    def __len__(self) -> int:
        return 5

    def _paused_response(
        self,
        *,
        reason: str,
        frontmost_app: str,
        pid: Optional[int],
        return_image: bool,
    ) -> Any:
        paused_summary = {
            "paused": True,
            "reason": reason,
            "mode": self.mode.value,
            "frontmost_app": frontmost_app,
            "frontmost_pid": pid,
            "a11y": {},
        }
        if return_image:
            from praisonaiagents.tools.base import multimodal_content, text_part

            return multimodal_content(
                text_part(json.dumps(paused_summary)),
                output=paused_summary,
            )
        return paused_summary

    def _build_a11y_summary(self, tree: A11yTree) -> Tuple[Dict[str, Any], str]:
        diff_res = self.ax_diff_engine.diff(tree)
        diff_text = diff_res.format_diff(app_name=tree.app_name, pid=tree.pid)
        summary = {
            "app_name": tree.app_name,
            "node_count": len(tree.nodes),
            "truncated": tree.truncated,
            "untrusted_header": tree.untrusted_header,
            "changed": diff_res.changed,
            "is_full_snapshot": diff_res.is_full_snapshot,
            "diff": diff_text,
            "added": list(diff_res.added),
            "modified": list(diff_res.modified),
            "removed": list(diff_res.removed),
            "fingerprint": diff_res.fingerprint,
            "nodes": [
                {"ref_id": n.ref_id, "role": n.role, "name": n.name}
                for n in tree.nodes[:50]
            ],
        }
        return summary, diff_res.fingerprint

    @staticmethod
    def _extract_rect_tuple(rect: Any) -> Optional[Tuple[float, float, float, float]]:
        if isinstance(rect, Mapping):
            try:
                return (
                    float(rect["x"]),
                    float(rect["y"]),
                    float(rect["width"]),
                    float(rect["height"]),
                )
            except (KeyError, TypeError, ValueError):
                return None
        if all(hasattr(rect, attr) for attr in ("x", "y", "width", "height")):
            try:
                return (
                    float(rect.x),
                    float(rect.y),
                    float(rect.width),
                    float(rect.height),
                )
            except (TypeError, ValueError):
                return None
        return None

    @classmethod
    def _all_secure_rects_covered(
        cls,
        discovered: Sequence[Any],
        masked: Sequence[Any],
        *,
        tol: float = 5.0,
    ) -> bool:
        masked_tuples = [
            t for t in (cls._extract_rect_tuple(m) for m in masked) if t is not None
        ]
        if not masked_tuples:
            return len(discovered) == 0
        for d in discovered:
            dt = cls._extract_rect_tuple(d)
            if dt is None:
                return False
            dx0, dy0, dw, dh = dt
            dx1, dy1 = dx0 + dw, dy0 + dh
            if not any(
                mx0 - tol <= dx0
                and my0 - tol <= dy0
                and mx0 + mw + tol >= dx1
                and my0 + mh + tol >= dy1
                for mx0, my0, mw, mh in masked_tuples
            ):
                return False
        return True

    def _snapshot_a11y_for_display(
        self,
        *,
        pid: Optional[int] = None,
        redact_secrets: bool = True,
        display_id: Optional[str] = None,
    ) -> A11yTree:
        """Call ``driver.snapshot_a11y`` forwarding ``display_id`` when supported."""
        if display_id is not None and str(display_id).strip():
            try:
                return self.driver.snapshot_a11y(
                    pid=pid,
                    redact_secrets=redact_secrets,
                    display_id=str(display_id).strip(),
                )
            except TypeError:
                pass
        return self.driver.snapshot_a11y(pid=pid, redact_secrets=redact_secrets)

    def _apply_secure_rect_masking(
        self,
        frame: FrameEnvelope,
        tree: Optional[A11yTree],
    ) -> Tuple[bool, int]:
        """Mask secure rects on raw RGB/RGBA/BGRA frames; fail closed on unmaskable or partial scans.

        Returns ``(safe_to_emit, masked_count)``.
        """
        if self.privacy is None:
            return True, 0

        frame_meta = getattr(frame, "metadata", None)
        meta_truncated = (
            isinstance(frame_meta, Mapping)
            and frame_meta.get("secure_rects_truncated") is True
        )
        pre_masked = (
            isinstance(frame_meta, Mapping)
            and frame_meta.get("secure_rects_masked") is True
            and not meta_truncated
        )
        pre_count = 0
        if pre_masked:
            try:
                pre_count = max(0, int(frame_meta.get("secure_rects_count", 0) or 0))
            except (TypeError, ValueError):
                pre_count = 0

        channels, _ = _detect_raw_pixel_spec(frame)
        is_raw = (
            channels is not None
            and frame.width > 0
            and frame.height > 0
            and len(frame.image_bytes) >= frame.width * frame.height * channels
        )

        if tree is None:
            if meta_truncated and not is_raw:
                logger.warning(
                    "Holding frame (fail-closed): native secure-rect scan was truncated on %r",
                    frame.mime_type,
                )
                return False, 0
            return True, pre_count

        from .privacy import collect_secure_rects

        secure_rects = collect_secure_rects(tree)
        tree_truncated = bool(getattr(tree, "truncated", False))

        # Fail closed if a truncated scan cannot guarantee every secure field was discovered.
        if meta_truncated and not is_raw:
            logger.warning(
                "Holding frame (fail-closed): native secure-rect scan was truncated on %r",
                frame.mime_type,
            )
            return False, 0

        if tree_truncated and not pre_masked:
            logger.warning(
                "Holding frame (fail-closed): accessibility snapshot was truncated without complete pre-masking"
            )
            return False, 0

        if not secure_rects:
            return True, pre_count

        if is_raw:
            frame.image_bytes = self.privacy.mask_secure_rects(
                frame.image_bytes,
                frame.width,
                frame.height,
                secure_rects,
                channels=channels,
            )
            return True, len(secure_rects)

        # Native Rust bridge pixel-masks AXSecureTextField rects prior to JPEG
        # encoding and attests via frame.metadata["secure_rects_masked"] = True.
        # Only trust pre-masking when it was complete (non-truncated) AND accounts
        # for every secure rect discovered in Python's accessibility snapshot.
        if pre_masked:
            if pre_count < len(secure_rects):
                logger.warning(
                    "Holding frame (fail-closed): tree found %d secure_rect(s) but native capture only masked %d",
                    len(secure_rects),
                    pre_count,
                )
                return False, 0
            masked_rects_meta = (
                frame_meta.get("masked_secure_rects")
                if isinstance(frame_meta, Mapping)
                else None
            )
            if isinstance(masked_rects_meta, (list, tuple)) and not self._all_secure_rects_covered(
                secure_rects, masked_rects_meta
            ):
                logger.warning(
                    "Holding frame (fail-closed): discovered secure_rect(s) not covered by native masked_secure_rects"
                )
                return False, 0
            return True, max(pre_count, len(secure_rects))

        # Fail closed: encoded or malformed frame with secure fields cannot be pixel-masked safely.
        logger.warning(
            "Holding frame (fail-closed): %d secure_rect(s) present on unmaskable format %r",
            len(secure_rects),
            frame.mime_type,
        )
        return False, 0

    def _evaluate_frame_gate(
        self,
        frame: FrameEnvelope,
        *,
        a11y_hash: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.frame_gate is None:
            return {"emit": True, "reason": "no_gate", "changed_cells": 0}
        channels, pixel_fmt = _detect_raw_pixel_spec(frame)
        if (
            channels is not None
            and pixel_fmt is not None
            and frame.width > 0
            and frame.height > 0
            and len(frame.image_bytes) >= frame.width * frame.height * channels
        ):
            fg = self.frame_gate.evaluate(
                frame.image_bytes,
                frame.width,
                frame.height,
                pixel_format=pixel_fmt,
                a11y_hash=a11y_hash,
            )
            if hasattr(self.telemetry, "record_frame_gate"):
                self.telemetry.record_frame_gate(emitted=fg.emit, reason=fg.reason)
            return {
                "emit": fg.emit,
                "reason": fg.reason,
                "changed_cells": fg.changed_cells,
                "max_luma_delta": fg.max_luma_delta,
            }

        digest = hashlib.sha256(frame.image_bytes or b"").hexdigest()[:16]
        emitted = self._last_encoded_hash is None or digest != self._last_encoded_hash
        reason = "initial_frame" if self._last_encoded_hash is None else (
            "encoded_changed" if emitted else "static"
        )
        self._last_encoded_hash = digest
        if hasattr(self.telemetry, "record_frame_gate"):
            self.telemetry.record_frame_gate(emitted=emitted, reason=reason)
        return {"emit": emitted, "reason": reason, "changed_cells": 0}

    def observe_screen(
        self,
        display_id: Optional[str] = None,
        include_a11y: bool = True,
        return_image: bool = False,
        model_requested: bool = False,
    ) -> Any:
        """Capture the current screen frame and optional redacted accessibility tree."""
        pid: Optional[int] = None
        frontmost_app = ""
        try:
            pid, frontmost_app = self.driver.frontmost_app()
        except Exception as exc:
            logger.warning("driver.frontmost_app() failed during observe_screen: %s", exc)

        is_secure_input = False
        try:
            is_secure_input = bool(self.driver.is_secure_input_active())
        except Exception as exc:
            logger.warning(
                "driver.is_secure_input_active() failed during observe_screen; failing closed: %s",
                exc,
            )
            is_secure_input = True

        window_title = _extract_window_title(self.driver)
        if self.privacy is not None:
            paused, pause_reason = self.privacy.should_pause_capture(
                app_name=frontmost_app,
                window_title=window_title,
                secure_input_active=is_secure_input,
            )
            if paused:
                return self._paused_response(
                    reason=pause_reason,
                    frontmost_app=frontmost_app,
                    pid=pid,
                    return_image=return_image,
                )

        # Always snapshot A11y when include_a11y=True OR privacy enforcement is enabled so
        # bundle_id, window-title pause rules, and secure-rect masking are NEVER bypassed.
        tree: Optional[A11yTree] = None
        a11y_summary: Dict[str, Any] = {}
        a11y_fingerprint: Optional[str] = None
        need_a11y = include_a11y or (self.privacy is not None)
        if need_a11y:
            t_a11y = time.perf_counter()
            try:
                tree = self._snapshot_a11y_for_display(
                    pid=pid,
                    redact_secrets=True,
                    display_id=display_id,
                )
            except Exception as exc:
                if include_a11y:
                    raise
                logger.warning(
                    "driver.snapshot_a11y() failed during privacy check; failing closed: %s",
                    exc,
                )
                return self._paused_response(
                    reason="privacy_a11y_unavailable",
                    frontmost_app=frontmost_app,
                    pid=pid,
                    return_image=return_image,
                )
            a11y_ms = (time.perf_counter() - t_a11y) * 1000.0
            if hasattr(self.telemetry, "record_a11y_snapshot_ms"):
                self.telemetry.record_a11y_snapshot_ms(a11y_ms)

            window_title = window_title or _extract_window_title(self.driver, tree)
            if self.privacy is not None:
                paused, pause_reason = self.privacy.should_pause_capture(
                    app_name=tree.app_name or frontmost_app,
                    bundle_id=tree.bundle_id,
                    window_title=window_title,
                    secure_input_active=is_secure_input,
                )
                if paused:
                    return self._paused_response(
                        reason=pause_reason,
                        frontmost_app=tree.app_name or frontmost_app,
                        pid=pid,
                        return_image=return_image,
                    )

            if include_a11y:
                self._last_a11y = tree
                a11y_summary, a11y_fingerprint = self._build_a11y_summary(tree)
                if self.smart_screenshot and not return_image:
                    trigger_reason = self.screenshot_policy.reason(
                        tree,
                        model_requested=model_requested,
                        consecutive_no_change=self.engine.progress_tracker.consecutive_no_change,
                        secure_input_active=is_secure_input,
                    )
                    if trigger_reason is None:
                        return {
                            "paused": False,
                            "screenshot_skipped": True,
                            "screenshot_skip_reason": "rich_a11y_tree",
                            "mode": self.mode.value,
                            "display_id": display_id or "",
                            "width": 0,
                            "height": 0,
                            "generation_id": getattr(self.frame_fence, "current_generation", 0),
                            "mime_type": "",
                            "image_bytes_len": 0,
                            "frontmost_app": tree.app_name or frontmost_app,
                            "frontmost_pid": pid,
                            "window_title": window_title,
                            "secure_rects_masked": 0,
                            "a11y": a11y_summary,
                        }

        t0 = time.perf_counter()
        frame = self.driver.capture_frame(display_id=display_id, app_scope=self.app_scope)
        cap_ms = (time.perf_counter() - t0) * 1000.0
        if hasattr(self.telemetry, "record_capture_ms"):
            self.telemetry.record_capture_ms(cap_ms)

        # Synchronize frame fence generation with observed frame.
        if hasattr(self.frame_fence, "current_generation"):
            while self.frame_fence.current_generation < frame.generation_id:
                self.frame_fence.advance()

        secure_rects_masked = 0
        if tree is not None:
            # If capture resolved to a non-primary display while display_id was omitted,
            # align the accessibility snapshot to that captured display before coverage checks.
            if (
                not display_id
                and getattr(frame, "display_id", None)
                and getattr(getattr(frame, "geometry", None), "is_primary", True) is False
            ):
                try:
                    tree = self._snapshot_a11y_for_display(
                        pid=pid,
                        redact_secrets=True,
                        display_id=frame.display_id,
                    )
                except Exception:
                    pass
            safe_to_emit, secure_rects_masked = self._apply_secure_rect_masking(frame, tree)
            if not safe_to_emit:
                return self._paused_response(
                    reason="unmaskable_secure_frame",
                    frontmost_app=tree.app_name or frontmost_app,
                    pid=pid,
                    return_image=return_image,
                )

        fg_info = self._evaluate_frame_gate(frame, a11y_hash=a11y_fingerprint)
        self._last_frame = frame

        if self.journal is not None and hasattr(self.journal, "record_frame"):
            try:
                self.journal.record_frame(
                    frame,
                    save_bytes=True,
                    extra={
                        "frontmost_app": frontmost_app,
                        "window_title": window_title,
                        "frame_gate": fg_info,
                    },
                )
            except Exception as exc:
                logger.debug("Journal record_frame failed: %s", exc)

        summary = {
            "paused": False,
            "mode": self.mode.value,
            "display_id": frame.display_id or frame.geometry.display_id,
            "width": frame.width,
            "height": frame.height,
            "generation_id": frame.generation_id,
            "mime_type": frame.mime_type,
            "image_bytes_len": len(frame.image_bytes),
            "frontmost_app": frontmost_app,
            "frontmost_pid": pid,
            "window_title": window_title,
            "secure_rects_masked": secure_rects_masked,
            "frame_gate": fg_info,
            "a11y": a11y_summary,
        }
        if return_image:
            from praisonaiagents.tools.base import image_part, multimodal_content, text_part

            from .perception.image_codec import ensure_png_or_jpeg

            encoded_bytes, encoded_mime = ensure_png_or_jpeg(frame)
            return multimodal_content(
                text_part(json.dumps(summary)),
                image_part(
                    encoded_bytes,
                    mime=encoded_mime,
                    name=f"frame-{frame.generation_id}",
                ),
                output=summary,
            )
        return summary

    def observe_screen_visual(
        self,
        display_id: Optional[str] = None,
        include_a11y: bool = True,
    ) -> Any:
        """Capture the current screen as a multimodal screenshot + redacted A11y summary.

        Returns a ``ToolResult`` containing both structured metadata text and the
        encoded screenshot ``image_part`` so vision-capable Chat agents can see the screen.
        """
        return self.observe_screen(
            display_id=display_id,
            include_a11y=include_a11y,
            return_image=True,
        )

    def observe(
        self,
        display_id: Optional[str] = None,
        include_a11y: bool = True,
        return_image: bool = False,
    ) -> Any:
        """Canonical alias delegating to :meth:`observe_screen`."""
        return self.observe_screen(
            display_id=display_id,
            include_a11y=include_a11y,
            return_image=return_image,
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
        """Capture a high-resolution NORM1000 ROI crop for ``inspect`` / zoom workflows."""
        pid: Optional[int] = None
        frontmost_app = ""
        try:
            pid, frontmost_app = self.driver.frontmost_app()
        except Exception as exc:
            logger.warning("driver.frontmost_app() failed during observe_region: %s", exc)

        is_secure_input = False
        try:
            is_secure_input = bool(self.driver.is_secure_input_active())
        except Exception as exc:
            logger.warning("driver.is_secure_input_active() failed; failing closed: %s", exc)
            is_secure_input = True

        tree = self.driver.snapshot_a11y(pid=pid, redact_secrets=True)
        window_title = _extract_window_title(self.driver, tree)
        if self.privacy is not None:
            paused, pause_reason = self.privacy.should_pause_capture(
                app_name=tree.app_name or frontmost_app,
                bundle_id=tree.bundle_id,
                window_title=window_title,
                secure_input_active=is_secure_input,
            )
            if paused:
                return self._paused_response(
                    reason=pause_reason,
                    frontmost_app=tree.app_name or frontmost_app,
                    pid=pid,
                    return_image=return_image,
                )

        frame = self.driver.capture_frame(display_id=display_id, app_scope=self.app_scope)
        safe_to_emit, masked_count = self._apply_secure_rect_masking(frame, tree)
        if not safe_to_emit:
            return self._paused_response(
                reason="unmaskable_secure_frame",
                frontmost_app=tree.app_name or frontmost_app,
                pid=pid,
                return_image=return_image,
            )

        roi = NormRect(x=float(x), y=float(y), width=float(width), height=float(height)).clamped()
        channels, pixel_fmt = _detect_raw_pixel_spec(frame)
        from .perception.image_codec import (
            crop_norm_rect,
            encode_raw_to_png,
            ensure_png_or_jpeg,
        )

        if (
            channels is not None
            and pixel_fmt is not None
            and frame.width > 0
            and frame.height > 0
            and len(frame.image_bytes) >= frame.width * frame.height * channels
        ):
            cropped_raw, crop_w, crop_h = crop_norm_rect(
                frame.image_bytes,
                frame.width,
                frame.height,
                roi,
                pixel_format=pixel_fmt,
            )
            png_bytes = encode_raw_to_png(cropped_raw, crop_w, crop_h, pixel_format=pixel_fmt)
            out_mime = "image/png"
        else:
            png_bytes, out_mime = ensure_png_or_jpeg(frame)
            crop_w, crop_h = frame.width, frame.height

        summary = {
            "paused": False,
            "mode": self.mode.value,
            "display_id": frame.display_id or frame.geometry.display_id,
            "generation_id": frame.generation_id,
            "roi": {"x": roi.x, "y": roi.y, "width": roi.width, "height": roi.height},
            "width": crop_w,
            "height": crop_h,
            "mime_type": out_mime,
            "image_bytes_len": len(png_bytes),
            "secure_rects_masked": masked_count,
        }
        if return_image:
            from praisonaiagents.tools.base import image_part, multimodal_content, text_part

            return multimodal_content(
                text_part(json.dumps(summary)),
                image_part(
                    png_bytes,
                    mime=out_mime,
                    name=f"region-{frame.generation_id}",
                ),
                output=summary,
            )
        summary["image_bytes"] = png_bytes
        return summary

    def _capture_privacy_checked_frame(
        self,
        *,
        display_id: Optional[str] = None,
    ) -> Tuple[Optional[FrameEnvelope], Optional[Dict[str, Any]], int]:
        """Capture one frame after privacy-pause checks and secure-rect masking.

        Returns ``(frame_or_None, paused_info_or_None, secure_rects_masked)``.
        """
        pid: Optional[int] = None
        frontmost_app = ""
        try:
            pid, frontmost_app = self.driver.frontmost_app()
        except Exception as exc:
            logger.warning("driver.frontmost_app() failed during privacy frame capture: %s", exc)

        is_secure_input = False
        try:
            is_secure_input = bool(self.driver.is_secure_input_active())
        except Exception as exc:
            logger.warning(
                "driver.is_secure_input_active() failed during privacy frame capture; failing closed: %s",
                exc,
            )
            is_secure_input = True

        window_title = _extract_window_title(self.driver)
        if self.privacy is not None:
            paused, pause_reason = self.privacy.should_pause_capture(
                app_name=frontmost_app,
                window_title=window_title,
                secure_input_active=is_secure_input,
            )
            if paused:
                return (
                    None,
                    {
                        "reason": pause_reason,
                        "frontmost_app": frontmost_app,
                        "frontmost_pid": pid,
                    },
                    0,
                )

        tree: Optional[A11yTree] = None
        if self.privacy is not None:
            try:
                tree = self._snapshot_a11y_for_display(
                    pid=pid,
                    redact_secrets=True,
                    display_id=display_id,
                )
            except Exception as exc:
                logger.warning(
                    "driver.snapshot_a11y() failed during privacy frame capture; failing closed: %s",
                    exc,
                )
                return (
                    None,
                    {
                        "reason": "privacy_a11y_unavailable",
                        "frontmost_app": frontmost_app,
                        "frontmost_pid": pid,
                    },
                    0,
                )
            window_title = window_title or _extract_window_title(self.driver, tree)
            paused, pause_reason = self.privacy.should_pause_capture(
                app_name=tree.app_name or frontmost_app,
                bundle_id=tree.bundle_id,
                window_title=window_title,
                secure_input_active=is_secure_input,
            )
            if paused:
                return (
                    None,
                    {
                        "reason": pause_reason,
                        "frontmost_app": tree.app_name or frontmost_app,
                        "frontmost_pid": pid,
                    },
                    0,
                )

        frame = self.driver.capture_frame(display_id=display_id, app_scope=self.app_scope)
        masked_count = 0
        if tree is not None:
            safe_to_emit, masked_count = self._apply_secure_rect_masking(frame, tree)
            if not safe_to_emit:
                return (
                    None,
                    {
                        "reason": "unmaskable_secure_frame",
                        "frontmost_app": tree.app_name or frontmost_app,
                        "frontmost_pid": pid,
                    },
                    0,
                )
        return frame, None, masked_count

    def wait_for_change(
        self,
        timeout_ms: int = 5000,
        poll_ms: int = 100,
        *,
        display_id: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> Dict[str, Any]:
        """Poll screen frames until visual pixels change or ``timeout_ms`` expires."""
        from .frame_gate import FrameGate

        t_start = float(clock())
        deadline = t_start + max(0.0, float(timeout_ms)) / 1000.0
        poll_s = max(0.0, float(poll_ms)) / 1000.0

        local_gate = FrameGate(heartbeat_s=0.0, clock=clock)
        baseline, paused_info, _ = self._capture_privacy_checked_frame(display_id=display_id)
        if paused_info is not None or baseline is None:
            info = paused_info or {"reason": "privacy_paused", "frontmost_app": "", "frontmost_pid": None}
            return {
                "changed": False,
                "paused": True,
                "elapsed_ms": round((float(clock()) - t_start) * 1000.0, 3),
                "polls": 0,
                "generation_id": getattr(self.frame_fence, "current_generation", 0),
                "reason": info["reason"],
                "frontmost_app": info["frontmost_app"],
                "frontmost_pid": info["frontmost_pid"],
            }
        channels, pixel_fmt = _detect_raw_pixel_spec(baseline)
        use_raw = (
            channels is not None
            and pixel_fmt is not None
            and baseline.width > 0
            and baseline.height > 0
            and len(baseline.image_bytes) >= baseline.width * baseline.height * channels
        )
        baseline_hash = hashlib.sha256(baseline.image_bytes or b"").hexdigest()
        if use_raw and pixel_fmt is not None:
            local_gate.evaluate(
                baseline.image_bytes,
                baseline.width,
                baseline.height,
                pixel_format=pixel_fmt,
            )

        polls = 0
        while True:
            if self.stopped or (self.preemption is not None and self.preemption.is_preempted):
                return {
                    "changed": False,
                    "paused": False,
                    "elapsed_ms": round((float(clock()) - t_start) * 1000.0, 3),
                    "polls": polls,
                    "generation_id": baseline.generation_id,
                    "reason": "preempted",
                }
            now = float(clock())
            if now >= deadline:
                return {
                    "changed": False,
                    "paused": False,
                    "elapsed_ms": round((now - t_start) * 1000.0, 3),
                    "polls": polls,
                    "generation_id": baseline.generation_id,
                    "reason": "timeout",
                }
            if poll_s > 0.0:
                sleep_fn(min(poll_s, max(0.0, deadline - now)))

            polls += 1
            cur, cur_paused, cur_masked = self._capture_privacy_checked_frame(
                display_id=display_id
            )
            if cur_paused is not None or cur is None:
                info = cur_paused or {"reason": "privacy_paused", "frontmost_app": "", "frontmost_pid": None}
                return {
                    "changed": False,
                    "paused": True,
                    "elapsed_ms": round((float(clock()) - t_start) * 1000.0, 3),
                    "polls": polls,
                    "generation_id": baseline.generation_id,
                    "reason": info["reason"],
                    "frontmost_app": info["frontmost_app"],
                    "frontmost_pid": info["frontmost_pid"],
                }
            c_ch, c_fmt = _detect_raw_pixel_spec(cur)
            if (
                use_raw
                and c_ch is not None
                and c_fmt is not None
                and cur.width > 0
                and cur.height > 0
                and len(cur.image_bytes) >= cur.width * cur.height * c_ch
            ):
                dec = local_gate.evaluate(
                    cur.image_bytes,
                    cur.width,
                    cur.height,
                    pixel_format=c_fmt,
                )
                if dec.emit and dec.reason == "luma_changed":
                    self._last_frame = cur
                    return {
                        "changed": True,
                        "paused": False,
                        "elapsed_ms": round((float(clock()) - t_start) * 1000.0, 3),
                        "polls": polls,
                        "generation_id": cur.generation_id,
                        "changed_cells": dec.changed_cells,
                        "secure_rects_masked": cur_masked,
                        "reason": "luma_changed",
                    }
            else:
                cur_hash = hashlib.sha256(cur.image_bytes or b"").hexdigest()
                if cur_hash != baseline_hash:
                    self._last_frame = cur
                    return {
                        "changed": True,
                        "paused": False,
                        "elapsed_ms": round((float(clock()) - t_start) * 1000.0, 3),
                        "polls": polls,
                        "generation_id": cur.generation_id,
                        "secure_rects_masked": cur_masked,
                        "reason": "frame_bytes_changed",
                    }

    def guide(
        self,
        instruction: str = "",
        x: Optional[float] = None,
        y: Optional[float] = None,
        label: str = "",
        kind: str = "pulse",
        ttl_ms: int = 4000,
        target_ref: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Guide the user visually via overlay without dispatching OS input."""
        if x is not None and y is not None:
            res = self.guide_highlight(
                x=float(x),
                y=float(y),
                label=label or instruction,
                kind=kind,
                ttl_ms=ttl_ms,
            )
            if instruction:
                res["instruction"] = instruction
            return res

        if instruction:
            action, tier = self.engine.resolve_action(
                instruction,
                frame=self._last_frame,
                a11y_tree=self._last_a11y,
                target_ref=target_ref,
            )
            pt = action.point if action is not None else None
            annotation = OverlayAnnotation(
                annotation_id=f"guide-{uuid.uuid4().hex[:10]}",
                kind=kind if pt is not None else "caption",
                point=pt,
                end_point=action.end_point if action is not None else None,
                label=label or instruction,
                ttl_ms=int(ttl_ms),
            )
            rendered = False
            if self.overlay is not None:
                self.overlay.show_annotation(annotation)
                rendered = True
            return {
                "annotation_id": annotation.annotation_id,
                "kind": annotation.kind,
                "point": {"x": pt.x, "y": pt.y} if pt is not None else None,
                "label": annotation.label,
                "instruction": instruction,
                "tier": tier,
                "rendered": rendered,
                "delivered_via": "overlay_guide",
            }

        return {
            "annotation_id": "",
            "kind": "caption",
            "point": None,
            "label": label,
            "rendered": False,
        }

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
    ) -> Dict[str, Any]:
        """Build a ``ComputerAction`` and execute it through ``LatencyEngine``."""
        if self.stopped:
            return {
                "success": False,
                "blocked_reason": "session_stopped",
                "message": "Computer session is stopped",
            }
        verb_norm = str(verb or "").strip().lower()
        if verb_norm in ("key", "key_press"):
            verb_norm = "press"
        point = (
            NormPoint(x=float(x), y=float(y)).clamped()
            if x is not None and y is not None
            else None
        )
        end_point = None
        if (
            "end_x" in kwargs
            and "end_y" in kwargs
            and kwargs["end_x"] is not None
            and kwargs["end_y"] is not None
        ):
            end_point = NormPoint(
                x=float(kwargs["end_x"]), y=float(kwargs["end_y"])
            ).clamped()
        elif isinstance(kwargs.get("end_point"), NormPoint):
            end_point = kwargs["end_point"].clamped()

        gen_id = (
            int(generation_id)
            if generation_id is not None
            else (self._last_frame.generation_id if self._last_frame is not None else None)
        )
        frame_display_id = (
            (self._last_frame.display_id or self._last_frame.geometry.display_id)
            if self._last_frame is not None
            else None
        )
        display_id = kwargs.get("display_id") or frame_display_id
        action_kwargs: Dict[str, Any] = {
            "verb": verb_norm,
            "point": point,
            "end_point": end_point,
            "text": str(text or ""),
            "key": str(key or ""),
            "keys": tuple(str(k) for k in (keys or ())),
            "delta_x": int(kwargs.get("delta_x", 0)),
            "delta_y": int(kwargs.get("delta_y", 0)),
            "target_ref": target_ref,
            "target_pid": kwargs.get("target_pid"),
            "app_name": str(kwargs.get("app_name", "")),
            "generation_id": gen_id,
            "duration_ms": int(kwargs.get("duration_ms", 0)),
            "metadata": dict(kwargs.get("metadata") or {}),
        }
        if display_id is not None:
            if "display_id" in getattr(ComputerAction, "__dataclass_fields__", ()):
                action_kwargs["display_id"] = str(display_id)
            else:
                action_kwargs["metadata"].setdefault("display_id", str(display_id))
        action = ComputerAction(**action_kwargs)
        res = self.engine.execute_action(
            action,
            frame=self._last_frame,
            a11y_tree=self._last_a11y,
            target_node=kwargs.get("target_node"),
            tier="DIRECT",
            label=str(
                kwargs.get("label", "")
                or f"{action.verb} {action.text or action.key or action.target_ref or ''}".strip()
            ),
        )
        return {
            "success": res.success,
            "action_id": res.action_id,
            "delivered_via": res.delivered_via,
            "message": res.message,
            "stale_fence": res.stale_fence,
            "blocked_reason": res.blocked_reason,
            "metadata": dict(res.metadata),
        }

    def annotate(
        self,
        kind: str = "box",
        x: Optional[float] = None,
        y: Optional[float] = None,
        width: Optional[float] = None,
        height: Optional[float] = None,
        label: str = "",
        color: str = "#38BDF8",
        ttl_ms: int = 4000,
        points: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """Build an ``OverlayAnnotation`` and render it via ``self.overlay``."""
        point = (
            NormPoint(x=float(x), y=float(y)).clamped()
            if x is not None and y is not None
            else None
        )
        rect = (
            NormRect(
                x=float(x),
                y=float(y),
                width=float(width),
                height=float(height),
            ).clamped()
            if x is not None
            and y is not None
            and width is not None
            and height is not None
            else None
        )
        norm_points: List[NormPoint] = []
        if points:
            for p in points:
                if isinstance(p, NormPoint):
                    norm_points.append(p.clamped())
                elif isinstance(p, (list, tuple)) and len(p) == 2:
                    norm_points.append(NormPoint(x=float(p[0]), y=float(p[1])).clamped())
                elif isinstance(p, Mapping) and "x" in p and "y" in p:
                    norm_points.append(
                        NormPoint(x=float(p["x"]), y=float(p["y"])).clamped()
                    )

        annotation = OverlayAnnotation(
            annotation_id=f"ann-{uuid.uuid4().hex[:10]}",
            kind=str(kind or "box"),
            rect=rect,
            point=point,
            points=tuple(norm_points),
            label=str(label or ""),
            color=str(color or "#38BDF8"),
            ttl_ms=int(ttl_ms),
        )
        rendered = False
        if self.overlay is not None:
            self.overlay.show_annotation(annotation)
            rendered = True
        return {
            "annotation_id": annotation.annotation_id,
            "kind": annotation.kind,
            "rect": (
                {"x": rect.x, "y": rect.y, "width": rect.width, "height": rect.height}
                if rect is not None
                else None
            ),
            "point": {"x": point.x, "y": point.y} if point is not None else None,
            "points": [{"x": p.x, "y": p.y} for p in norm_points],
            "label": annotation.label,
            "color": annotation.color,
            "ttl_ms": annotation.ttl_ms,
            "rendered": rendered,
        }

    def guide_highlight(
        self,
        x: float,
        y: float,
        label: str = "",
        kind: str = "pulse",
        ttl_ms: int = 4000,
    ) -> Dict[str, Any]:
        """Render a visual guidance highlight on the transparent overlay without OS input."""
        pt = NormPoint(x=float(x), y=float(y)).clamped()
        annotation = OverlayAnnotation(
            annotation_id=f"hl-{uuid.uuid4().hex[:10]}",
            kind=kind,
            point=pt,
            label=label,
            ttl_ms=int(ttl_ms),
        )
        rendered = False
        if self.overlay is not None:
            self.overlay.show_annotation(annotation)
            rendered = True
        return {
            "annotation_id": annotation.annotation_id,
            "kind": annotation.kind,
            "point": {"x": pt.x, "y": pt.y},
            "label": annotation.label,
            "rendered": rendered,
        }

    def perform_action(
        self,
        instruction: str,
        target_ref: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Resolve and execute a computer action subject to mode and safety guards."""
        if self.stopped:
            return {
                "success": False,
                "blocked_reason": "session_stopped",
                "message": "Computer session is stopped",
            }
        # Parse compact DSL lines directly if possible; otherwise route through 4-tier engine.
        dsl_action = parse_action_line(instruction)
        if dsl_action is not None:
            if target_ref and not dsl_action.target_ref:
                dsl_action.target_ref = target_ref
            if self._last_frame is not None and dsl_action.generation_id is None:
                dsl_action.generation_id = self._last_frame.generation_id
            if self._last_frame is not None:
                frame_disp = self._last_frame.display_id or self._last_frame.geometry.display_id
                if frame_disp and hasattr(dsl_action, "display_id") and not getattr(dsl_action, "display_id", None):
                    dsl_action.display_id = frame_disp
            res = self.engine.execute_action(
                dsl_action,
                frame=self._last_frame,
                a11y_tree=self._last_a11y,
                tier="DSL",
                label=instruction,
            )
        else:
            res = self.engine.run_instruction(
                instruction,
                frame=self._last_frame,
                a11y_tree=self._last_a11y,
                target_ref=target_ref,
            )
        return {
            "success": res.success,
            "action_id": res.action_id,
            "delivered_via": res.delivered_via,
            "message": res.message,
            "stale_fence": res.stale_fence,
            "blocked_reason": res.blocked_reason,
            "metadata": dict(res.metadata),
        }

    def run_batched_plan(
        self,
        steps: Sequence[Union[BatchStep, Mapping[str, Any], str]],
        observer: Optional[Callable[[], Any]] = None,
    ) -> Dict[str, Any]:
        """Execute a multi-step intent plan locally with optional wait predicates."""
        if self.stopped or (self.preemption is not None and getattr(self.preemption, "is_preempted", False)):
            return {
                "success": False,
                "completed_steps": 0,
                "total_steps": len(steps),
                "error": (
                    "session_stopped"
                    if self.stopped
                    else f"preempted:{getattr(self.preemption, 'last_reason', '') or 'human_preemption'}"
                ),
            }
        coerced = [_coerce_batch_step(s) for s in steps]
        if self._last_frame is not None:
            frame_disp = self._last_frame.display_id or self._last_frame.geometry.display_id
            for step in coerced:
                if step.action.generation_id is None:
                    step.action.generation_id = self._last_frame.generation_id
                if frame_disp and hasattr(step.action, "display_id") and not getattr(step.action, "display_id", None):
                    step.action.display_id = frame_disp
        obs_fn = observer or (lambda: self.observe_screen(include_a11y=False))
        batch_res = self.router.execute_batched_plan(
            coerced, obs_fn, frame=self._last_frame
        )
        return {
            "success": batch_res.success,
            "completed_steps": batch_res.completed_steps,
            "total_steps": batch_res.total_steps,
            "failed_step": batch_res.failed_step,
            "error": batch_res.error,
            "results": [
                {
                    "success": r.success,
                    "delivered_via": r.delivered_via,
                    "blocked_reason": r.blocked_reason,
                    "message": r.message,
                }
                for r in batch_res.results
            ],
        }

    def stop_computer_session(self) -> Dict[str, Any]:
        """Stop the computer session, preempt active actions, release modifiers, and clear overlays."""
        t0 = time.perf_counter()
        self.stopped = True
        self._stop_preemption_monitor()
        unregister_notif = getattr(self.driver, "unregister_notification_handler", None)
        if callable(unregister_notif) and self._bridge_notif_handlers:
            handlers_to_remove = list(self._bridge_notif_handlers)
            self._bridge_notif_handlers.clear()
            for method, handler in handlers_to_remove:
                try:
                    unregister_notif(method, handler)
                except Exception as exc:
                    logger.debug(
                        "unregister_notification_handler(%s) failed on stop: %s",
                        method,
                        exc,
                    )
        released_via_preemption = False
        if self.preemption is not None:
            preempt_fn = getattr(self.preemption, "preempt", None)
            if callable(preempt_fn):
                try:
                    preempt_fn("session_stopped")
                    released_via_preemption = (
                        getattr(self.preemption, "release_modifiers", None) is not None
                    )
                except Exception as exc:
                    logger.warning("preemption.preempt failed on stop: %s", exc)
        if not released_via_preemption:
            try:
                self.driver.release_all_modifiers()
            except Exception as exc:
                logger.warning("release_all_modifiers failed on stop: %s", exc)
        if self.overlay is not None:
            try:
                self.overlay.clear()
            except Exception as exc:
                logger.warning("overlay.clear failed on stop: %s", exc)
        stop_ms = (time.perf_counter() - t0) * 1000.0
        if hasattr(self.telemetry, "record_stop_ack_ms"):
            self.telemetry.record_stop_ack_ms(stop_ms)
        return {
            "stopped": True,
            "preempted": bool(getattr(self.preemption, "is_preempted", False)),
            "modifiers_released": True,
            "stop_ack_ms": round(stop_ms, 3),
        }


def computer_tools_from_config(config: Mapping[str, Any]) -> ComputerTools:
    """Build :class:`ComputerTools` from a YAML/dict configuration block.

    Supports either ``{"computer": {"mode": "guide", "app_scope": ["Safari"], "safety": "strict"}}``
    or a flat ``{"mode": "guide", "app_scope": ["Safari"], "safety": "strict"}`` mapping.
    """
    section = config.get("computer") if isinstance(config.get("computer"), Mapping) else config
    mode = _normalize_mode(section.get("mode", "guide"))

    raw_scope = section.get("app_scope")
    if isinstance(raw_scope, str):
        app_scope: Optional[List[str]] = [raw_scope]
    elif isinstance(raw_scope, Sequence):
        app_scope = [str(x) for x in raw_scope if str(x).strip()]
    else:
        app_scope = None

    safety_level = str(section.get("safety", "default")).strip().lower()
    from .safety import RepeatGuard, SafetyFirewall

    if safety_level == "strict":
        safety = SafetyFirewall(repeat_guard=RepeatGuard(limit=2))
    else:
        safety = SafetyFirewall()

    driver_name = str(section.get("driver", "mock" if mode is ExecutionMode.DRY_RUN else "auto"))
    from .drivers import create_driver

    driver = create_driver(driver_name)

    model = section.get("model")
    ollama_base_url = section.get("ollama_base_url")
    base_url = section.get("base_url")
    api_key = section.get("api_key")
    local_only = bool(section.get("local_only", False))
    smart_screenshot = bool(section.get("smart_screenshot", False))
    verify_post_action = bool(section.get("verify_post_action", False))

    return ComputerTools(
        mode=mode,
        driver=driver,
        app_scope=app_scope,
        safety=safety,
        model=str(model) if model else None,
        ollama_base_url=str(ollama_base_url) if ollama_base_url else None,
        base_url=str(base_url) if base_url else None,
        api_key=str(api_key) if api_key else None,
        local_only=local_only,
        smart_screenshot=smart_screenshot,
        verify_post_action=verify_post_action,
    )


__all__ = ["ComputerTools", "computer_tools_from_config"]
