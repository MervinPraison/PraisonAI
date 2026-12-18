"""DesktopBridgeOverlay: ``VisualOverlayProtocol`` implementation over ``DesktopBridgeDriver``.

Forwards visual overlay annotations, cursor indicators, status/trust state,
and canonical ``ConfirmPill`` requests over the authenticated local IPC bridge
to the Tauri Desktop overlay windows, failing closed on any timeout or IPC error.
"""

from __future__ import annotations

import inspect
import logging
import math
import re
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence

from praisonaiagents.computer.protocols import (
    ConfirmPillRequest,
    ConfirmPillResult,
    DisplayGeometry,
    NormPoint,
    OverlayAnnotation,
)

if TYPE_CHECKING:
    from praisonai.computer.drivers.bridge import DesktopBridgeDriver

logger = logging.getLogger(__name__)

MIN_CONFIRM_GRACE_MS: int = 300
DEFAULT_CONFIRM_TIMEOUT_S: float = 60.0
MIN_CONFIRM_TIMEOUT_S: float = 0.1
MAX_CONFIRM_TIMEOUT_S: float = 300.0
CONFIRM_RPC_HEADROOM_S: float = 5.0
MAX_CONFIRM_RPC_TIMEOUT_S: float = MAX_CONFIRM_TIMEOUT_S + CONFIRM_RPC_HEADROOM_S
DISMISS_CONFIRM_TIMEOUT_S: float = 2.0


def _compute_confirm_rpc_timeout(confirm_timeout_s: float) -> float:
    """Return an RPC wait timeout with headroom above the Rust ConfirmPill timer."""
    clamped = min(
        max(float(confirm_timeout_s), MIN_CONFIRM_TIMEOUT_S),
        MAX_CONFIRM_TIMEOUT_S,
    )
    headroom = (
        CONFIRM_RPC_HEADROOM_S
        if clamped >= CONFIRM_RPC_HEADROOM_S
        else min(CONFIRM_RPC_HEADROOM_S, max(0.15, clamped * 0.5))
    )
    return min(clamped + headroom, MAX_CONFIRM_RPC_TIMEOUT_S)


def serialize_annotation(annotation: OverlayAnnotation) -> Dict[str, Any]:
    """Serialize an ``OverlayAnnotation`` into a JSON-safe ``NORM1000`` dictionary."""
    data: Dict[str, Any] = {
        "annotation_id": str(annotation.annotation_id),
        "kind": str(annotation.kind),
        "label": str(annotation.label),
        "color": str(annotation.color),
        "ttl_ms": int(annotation.ttl_ms),
    }
    if annotation.rect is not None:
        rect = annotation.rect.clamped()
        data["rect"] = {
            "x": rect.x,
            "y": rect.y,
            "width": rect.width,
            "height": rect.height,
        }
    if annotation.point is not None:
        pt = annotation.point.clamped()
        data["point"] = {"x": pt.x, "y": pt.y}
    if annotation.end_point is not None:
        end_pt = annotation.end_point.clamped()
        data["end_point"] = {"x": end_pt.x, "y": end_pt.y}
    if annotation.points:
        data["points"] = [
            {"x": pt.x, "y": pt.y}
            for pt in (p.clamped() for p in annotation.points)
        ]
    if annotation.window_id is not None:
        data["window_id"] = str(annotation.window_id)
    return data


_INTERNAL_REASON_CODE_RE = re.compile(r"^[a-z][a-z0-9_]*(?::.*)?$")


def _humanize_confirm_summary(request: ConfirmPillRequest, raw_reason: str, fallback: str) -> str:
    """Return a user-friendly summary for ConfirmPill without exposing raw machine reason codes."""
    reason_str = raw_reason.strip()
    if reason_str and not _INTERNAL_REASON_CODE_RE.match(reason_str):
        return reason_str

    action = request.action
    meta = action.metadata if isinstance(action.metadata, Mapping) else {}
    explicit_label = str(meta.get("label") or meta.get("target_label") or "").strip()
    if explicit_label:
        return explicit_label

    if not reason_str:
        return fallback

    verb = (action.verb or "").strip().lower()
    if verb == "launch":
        target = (action.app_name or action.text or request.app_name or "").strip()
        return f"Open {target}" if target else "Open application"
    if verb == "spotlight":
        query = (action.text or "").strip()
        return f"Open Spotlight ({query})" if query else "Open Spotlight"
    if verb in ("type", "paste"):
        preview = " ".join((action.text or "").split()).strip()
        if len(preview) > 40:
            preview = preview[:37] + "..."
        return f'Type "{preview}"' if preview else "Type text"
    if verb == "hotkey":
        chord = "+".join(action.keys) if action.keys else (action.key or "")
        return f"Press {chord}" if chord else "Press shortcut"
    if verb == "press":
        key_str = action.key or ("+".join(action.keys) if action.keys else "")
        return f"Press {key_str}" if key_str else "Press key"
    if verb in ("click", "double_click", "right_click"):
        verb_title = verb.replace("_", " ").capitalize()
        target = (action.target_ref or request.app_name or action.app_name or "").strip()
        return f"{verb_title} in {target}" if target else verb_title
    return fallback or reason_str


def build_confirm_pill_payload(
    request: ConfirmPillRequest,
    *,
    grace_ms: int = MIN_CONFIRM_GRACE_MS,
    locale: Optional[str] = None,
    display_id: Optional[str] = None,
    session_sigil: str = "",
    display_geometry: Optional[DisplayGeometry] = None,
    x: Optional[float] = None,
    y: Optional[float] = None,
) -> Dict[str, Any]:
    """Build the canonical ``ConfirmPillPayload`` JSON dictionary matching Rust ``schema.rs``.

    Matches ``src/praisonai-desktop/tests/contracts/confirm_pill_request.json``:
    - Pairs Python-side fields (``request_id``, ``reason``, ``app_name``, ``anchor_norm``,
      ``timeout_s``, ``display_id``) with Overlay-side fields (``action_id``, ``summary``,
      ``target_app``, ``x``, ``y``, ``grace_ms``, ``locale``, ``session_sigil``).
    - Enforces the ``>= 300 ms`` anti-clickjacking grace floor.
    - Clamps ``anchor_norm`` to ``NORM1000`` ``[0.0, 1000.0]``.
    """
    req_id = str(request.request_id)
    raw_reason = str(request.reason or "")
    fallback_summary = (
        f"{request.action.verb} "
        f"{request.action.text or request.action.key or request.action.target_ref or ''}"
    ).strip()
    reason = raw_reason or fallback_summary
    summary = _humanize_confirm_summary(request, raw_reason, fallback_summary)
    app_name = str(request.app_name or request.action.app_name or "")
    sigil = str(request.session_sigil or session_sigil or "")
    effective_display_id = (
        request.display_id if request.display_id is not None else display_id
    )

    raw_timeout = float(request.timeout_s)
    timeout_s = (
        raw_timeout
        if (math.isfinite(raw_timeout) and raw_timeout > 0.0)
        else DEFAULT_CONFIRM_TIMEOUT_S
    )
    effective_grace_ms = max(MIN_CONFIRM_GRACE_MS, int(grace_ms))

    anchor = request.anchor if request.anchor is not None else request.action.point
    clamped_anchor = anchor.clamped() if anchor is not None else None

    if x is not None and y is not None:
        px, py = float(x), float(y)
    elif display_geometry is not None and clamped_anchor is not None:
        px, py = clamped_anchor.to_display_points(display_geometry)
    else:
        px, py = 0.0, 0.0

    payload: Dict[str, Any] = {
        "request_id": req_id,
        "reason": reason,
        "app_name": app_name,
    }
    if clamped_anchor is not None:
        payload["anchor_norm"] = {"x": clamped_anchor.x, "y": clamped_anchor.y}
    payload["timeout_s"] = timeout_s
    if effective_display_id is not None:
        payload["display_id"] = str(effective_display_id)
    payload["action_id"] = req_id
    payload["summary"] = summary
    payload["target_app"] = app_name
    payload["x"] = px
    payload["y"] = py
    payload["grace_ms"] = effective_grace_ms
    if locale is not None:
        payload["locale"] = str(locale)
    payload["session_sigil"] = sigil
    return payload


def parse_confirm_pill_result(request_id: str, raw: Any) -> ConfirmPillResult:
    """Parse a bridge confirmation response into a fail-closed ``ConfirmPillResult``."""
    if not isinstance(raw, Mapping):
        return ConfirmPillResult(
            request_id=request_id,
            approved=False,
            reason="invalid_confirm_response",
            physical_verified=False,
            timed_out=False,
        )

    resp_id = str(raw.get("request_id") or raw.get("action_id") or "").strip()
    if resp_id and resp_id != request_id:
        return ConfirmPillResult(
            request_id=request_id,
            approved=False,
            reason="request_id_mismatch",
            physical_verified=False,
            timed_out=False,
        )

    decision_str = str(raw.get("decision") or "").strip().lower()
    raw_reason = str(raw.get("reason") or "")
    timed_out = (
        bool(raw.get("timed_out", False))
        or decision_str == "timeout"
        or raw_reason.strip().lower() in {"timeout", "timed_out"}
    )

    if "approved" in raw:
        approved = raw.get("approved") is True
    elif decision_str:
        approved = decision_str == "allow"
    else:
        approved = False

    if timed_out:
        approved = False

    physical_verified = bool(raw.get("physical_verified", False))
    reason = raw_reason or (
        "" if approved else ("timed_out" if timed_out else "denied")
    )
    return ConfirmPillResult(
        request_id=request_id,
        approved=approved,
        reason=reason,
        physical_verified=physical_verified,
        timed_out=timed_out,
    )


class DesktopBridgeOverlay:
    """``VisualOverlayProtocol`` adapter backed by a :class:`DesktopBridgeDriver`."""

    def __init__(
        self,
        driver: "DesktopBridgeDriver",
        *,
        display_id: Optional[str] = None,
        locale: Optional[str] = None,
        session_sigil: str = "",
        grace_ms: int = MIN_CONFIRM_GRACE_MS,
    ) -> None:
        self.driver = driver
        self.display_id: Optional[str] = display_id
        self.locale: Optional[str] = locale
        self.session_sigil: str = str(session_sigil or "")
        self.grace_ms: int = max(MIN_CONFIRM_GRACE_MS, int(grace_ms))
        self._is_open: bool = False

    @property
    def is_open(self) -> bool:
        """Return True if ``open()`` succeeded and ``close()`` has not been called."""
        return self._is_open

    def open(self, *, display_id: Optional[str] = None) -> Dict[str, Any]:
        """Open the desktop overlay surfaces via ``overlay_open`` RPC."""
        target_display = display_id if display_id is not None else self.display_id
        res = self.driver.call_rpc("overlay_open", {"display_id": target_display})
        self._is_open = True
        if isinstance(res, Mapping):
            return dict(res)
        return {"ok": True if res is None else bool(res)}

    def show_annotation(
        self,
        annotation: OverlayAnnotation,
        *,
        display_id: Optional[str] = None,
    ) -> None:
        """Display a single ``OverlayAnnotation`` via ``overlay_annotate`` RPC."""
        self.show_annotations([annotation], display_id=display_id)

    def show_annotations(
        self,
        annotations: Sequence[OverlayAnnotation],
        *,
        display_id: Optional[str] = None,
    ) -> None:
        """Display one or more ``OverlayAnnotation`` items via ``overlay_annotate`` RPC."""
        if not annotations:
            return
        target_display = display_id if display_id is not None else self.display_id
        if not self._is_open:
            self.open(display_id=target_display)
        serialized: List[Dict[str, Any]] = [
            serialize_annotation(ann) for ann in annotations
        ]
        self.driver.call_rpc(
            "overlay_annotate",
            {
                "display_id": target_display,
                "annotations": serialized,
            },
        )

    def show_cursor(
        self,
        point: NormPoint,
        label: str = "",
        *,
        visible: bool = True,
        state: str = "active",
        display_id: Optional[str] = None,
    ) -> None:
        """Position and render the overlay cursor indicator via ``overlay_cursor`` RPC."""
        pt = point.clamped()
        target_display = display_id if display_id is not None else self.display_id
        if not self._is_open and visible:
            self.open(display_id=target_display)
        self.driver.call_rpc(
            "overlay_cursor",
            {
                "x": pt.x,
                "y": pt.y,
                "visible": bool(visible),
                "state": str(state or "active"),
                "label": str(label or ""),
                "display_id": target_display,
            },
        )

    def hide_cursor(self, *, display_id: Optional[str] = None) -> None:
        """Hide the overlay cursor indicator via ``overlay_cursor`` RPC."""
        self.show_cursor(
            NormPoint(0.0, 0.0),
            label="",
            visible=False,
            state="hidden",
            display_id=display_id,
        )

    def set_trust_state(
        self,
        state: str,
        message: str = "",
        *,
        privacy_masked: bool = False,
        session_sigil: Optional[str] = None,
    ) -> None:
        """Update the overlay HUD status and visual trust mode via ``overlay_status`` RPC."""
        payload: Dict[str, Any] = {
            "state": str(state),
            "mode": str(state).strip().lower() or "active",
            "message": str(message),
            "status": str(message),
            "privacy_masked": bool(privacy_masked),
        }
        sigil = session_sigil if session_sigil is not None else self.session_sigil
        if sigil:
            payload["session_sigil"] = str(sigil)
        self.driver.call_rpc("overlay_status", payload)

    def set_status(
        self,
        message: str,
        *,
        state: str = "active",
        privacy_masked: bool = False,
        session_sigil: Optional[str] = None,
    ) -> None:
        """Update the overlay HUD status message via ``overlay_status`` RPC."""
        self.set_trust_state(
            state,
            message,
            privacy_masked=privacy_masked,
            session_sigil=session_sigil,
        )

    def _call_rpc_with_timeout(
        self,
        method: str,
        params: Dict[str, Any],
        *,
        timeout_s: Optional[float] = None,
    ) -> Any:
        """Invoke ``driver.call_rpc`` forwarding ``timeout_s`` when supported."""
        call_rpc = self.driver.call_rpc
        if timeout_s is None:
            return call_rpc(method, params)
        try:
            sig = inspect.signature(call_rpc)
            accepts_timeout = "timeout_s" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_timeout = True
        if accepts_timeout:
            return call_rpc(method, params, timeout_s=timeout_s)
        return call_rpc(method, params)

    def _dismiss_confirm_best_effort(
        self, request_id: str, *, reason: str = "timeout"
    ) -> None:
        """Best-effort dismiss so a timed-out ConfirmPill is not left stranded on screen."""
        try:
            self._call_rpc_with_timeout(
                "dismiss_confirm",
                {
                    "request_id": request_id,
                    "action_id": request_id,
                    "reason": reason,
                },
                timeout_s=DISMISS_CONFIRM_TIMEOUT_S,
            )
        except Exception as exc:
            logger.debug(
                "Best-effort dismiss_confirm failed for %s: %s",
                request_id,
                exc,
            )

    def request_confirmation(
        self,
        request: ConfirmPillRequest,
        *,
        display_geometry: Optional[DisplayGeometry] = None,
    ) -> ConfirmPillResult:
        """Present a target-anchored ``ConfirmPill`` via ``confirm_request`` RPC.

        Always fails closed (``approved=False``) on timeout, RPC error,
        invalid payload, or mismatched ``request_id``.
        """
        payload = build_confirm_pill_payload(
            request,
            grace_ms=self.grace_ms,
            locale=self.locale,
            display_id=self.display_id,
            session_sigil=self.session_sigil,
            display_geometry=display_geometry,
        )
        # Keyboard actions (type/press/hotkey) have no pointer anchor; center
        # the ConfirmPill (NORM1000 500,500 == 0.5,0.5) instead of pinning to (12, 12).
        if payload.get("anchor_norm") is None:
            center_norm = NormPoint(500.0, 500.0)
            payload["anchor_norm"] = {"x": center_norm.x, "y": center_norm.y}
            if display_geometry is not None:
                cx, cy = center_norm.to_display_points(display_geometry)
                payload["x"] = cx
                payload["y"] = cy
            elif payload.get("x") == 0.0 and payload.get("y") == 0.0:
                payload["x"] = 0.5
                payload["y"] = 0.5
        confirm_timeout = float(payload["timeout_s"])
        rpc_timeout = _compute_confirm_rpc_timeout(confirm_timeout)

        decision_event = threading.Event()
        decision_box: Dict[str, Any] = {}
        register_fn = getattr(self.driver, "register_notification_handler", None)
        unregister_fn = getattr(self.driver, "unregister_notification_handler", None)
        registered = False

        def _on_confirm_decision(params: Dict[str, Any]) -> None:
            if not isinstance(params, Mapping):
                return
            notif_id = str(params.get("request_id") or params.get("action_id") or "")
            if notif_id == request.request_id:
                decision_box["params"] = dict(params)
                decision_event.set()

        if callable(register_fn):
            try:
                register_fn("confirm_decision", _on_confirm_decision)
                registered = True
            except Exception as exc:
                logger.debug(
                    "Failed to register confirm_decision notification handler: %s", exc
                )

        try:
            res = self._call_rpc_with_timeout(
                "confirm_request", payload, timeout_s=rpc_timeout
            )
            if isinstance(res, Mapping) and (
                res.get("pending") is True
                or str(res.get("status") or "").strip().lower() == "pending"
            ):
                if not decision_event.wait(timeout=confirm_timeout):
                    self._dismiss_confirm_best_effort(
                        request.request_id, reason="timeout"
                    )
                    return ConfirmPillResult(
                        request_id=request.request_id,
                        approved=False,
                        reason="confirmation_timed_out",
                        physical_verified=False,
                        timed_out=True,
                    )
                return parse_confirm_pill_result(
                    request.request_id, decision_box.get("params")
                )
            return parse_confirm_pill_result(request.request_id, res)
        except TimeoutError as exc:
            logger.warning(
                "DesktopBridgeOverlay confirm_request timed out for %s: %s",
                request.request_id,
                exc,
            )
            self._dismiss_confirm_best_effort(request.request_id, reason="timeout")
            return ConfirmPillResult(
                request_id=request.request_id,
                approved=False,
                reason=f"confirmation_timed_out:{exc}",
                physical_verified=False,
                timed_out=True,
            )
        except Exception as exc:
            logger.warning(
                "DesktopBridgeOverlay confirm_request failed for %s; failing closed: %s",
                request.request_id,
                exc,
            )
            return ConfirmPillResult(
                request_id=request.request_id,
                approved=False,
                reason=f"bridge_error:{exc}",
                physical_verified=False,
                timed_out=False,
            )
        finally:
            if registered and callable(unregister_fn):
                try:
                    unregister_fn("confirm_decision", _on_confirm_decision)
                except Exception as exc:
                    logger.debug(
                        "Failed to unregister confirm_decision notification handler: %s",
                        exc,
                    )

    def clear(self, annotation_id: Optional[str] = None) -> None:
        """Clear a single annotation by ID or all annotations when ``None``."""
        self.driver.call_rpc("overlay_clear", {"annotation_id": annotation_id})

    def close(self) -> None:
        """Tear down overlay surfaces via ``overlay_close`` RPC."""
        self._is_open = False
        try:
            self.driver.call_rpc("overlay_close", {})
        except Exception as exc:
            logger.warning("DesktopBridgeOverlay overlay_close failed: %s", exc)


__all__ = [
    "MIN_CONFIRM_GRACE_MS",
    "DEFAULT_CONFIRM_TIMEOUT_S",
    "serialize_annotation",
    "build_confirm_pill_payload",
    "parse_confirm_pill_result",
    "DesktopBridgeOverlay",
]
