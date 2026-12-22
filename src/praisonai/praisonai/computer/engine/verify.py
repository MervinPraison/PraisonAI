"""Post-action verification using OS predicates, ROI digests, and optional System-1 decider."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from praisonaiagents.computer.protocols import (
    NORM_SCALE,
    A11yNode,
    A11yTree,
    ComputerAction,
    FrameEnvelope,
    NormPoint,
    NormRect,
)

from ..frame_gate import roi_digest

logger = logging.getLogger(__name__)

VALID_VERIFY_POLICIES = frozenset({"off", "os_roi", "os_then_decider"})

_POSITIVE_DECIDER_SYMBOLS = frozenset({"yes", "y", "confirmed", "pass", "true", "ok", "1", "a"})
_NEGATIVE_DECIDER_SYMBOLS = frozenset({"no", "n", "contradicted", "fail", "false", "0", "b"})


@dataclass(frozen=True)
class VerificationVerdict:
    """Structured verdict from :class:`PostActionVerifier`."""

    status: str  # "confirmed" | "contradicted" | "uncertain"
    method: str  # "off" | "os_predicate" | "roi_digest" | "decider" | "none"
    detail: str = ""
    confidence: float = 0.0


def _padded_roi(point: Optional[NormPoint], pad: float = 40.0) -> Optional[NormRect]:
    """Build a ``±pad`` NORM1000 ROI box centered around ``point``."""
    if point is None:
        return None
    pt = point.clamped()
    x0 = max(0.0, pt.x - pad)
    y0 = max(0.0, pt.y - pad)
    x1 = min(NORM_SCALE, pt.x + pad)
    y1 = min(NORM_SCALE, pt.y + pad)
    return NormRect(
        x=x0,
        y=y0,
        width=max(1.0, x1 - x0),
        height=max(1.0, y1 - y0),
    ).clamped()


def _detect_raw_channels(frame: FrameEnvelope) -> Optional[int]:
    mime = (frame.mime_type or "").strip().lower()
    if mime in ("rgb", "raw/rgb", "image/rgb", "image/x-raw-rgb", "bgr", "raw/bgr"):
        return 3
    if mime in (
        "rgba",
        "raw/rgba",
        "image/rgba",
        "image/x-raw-rgba",
        "bgra",
        "raw/bgra",
        "image/bgra",
        "image/x-raw-bgra",
    ):
        return 4
    if mime in ("raw", "application/octet-stream") and frame.width > 0 and frame.height > 0:
        n = len(frame.image_bytes)
        if n == frame.width * frame.height * 3:
            return 3
        if n == frame.width * frame.height * 4:
            return 4
    return None


def _frame_roi_digest(frame: Optional[FrameEnvelope], roi: Optional[NormRect]) -> Optional[str]:
    """Compute a deterministic digest for ``roi`` inside ``frame``."""
    if frame is None or not frame.image_bytes:
        return None
    channels = _detect_raw_channels(frame)
    if (
        channels is not None
        and frame.width > 0
        and frame.height > 0
        and len(frame.image_bytes) >= frame.width * frame.height * channels
    ):
        return roi_digest(
            frame.image_bytes,
            frame.width,
            frame.height,
            roi,
            channels=channels,
        )
    return hashlib.blake2b(frame.image_bytes, digest_size=8).hexdigest()


def _iter_a11y_nodes(tree: Optional[A11yTree]) -> List[A11yNode]:
    if tree is None:
        return []
    out: List[A11yNode] = []
    stack = list(reversed(tree.nodes))
    while stack:
        node = stack.pop()
        out.append(node)
        if node.children:
            stack.extend(reversed(node.children))
    return out


def _focused_signature(tree: Optional[A11yTree]) -> Optional[Tuple[str, str, str]]:
    for node in _iter_a11y_nodes(tree):
        if node.focused:
            return (node.ref_id, node.role, node.name)
    return None


def _a11y_fingerprint(tree: Optional[A11yTree]) -> Optional[str]:
    if tree is None:
        return None
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update((tree.app_name or "").encode("utf-8", errors="ignore"))
    hasher.update(b"\x00")
    for node in _iter_a11y_nodes(tree):
        part = f"{node.ref_id}|{node.role}|{node.name}|{node.value}|{int(node.enabled)}|{int(node.focused)}\n"
        hasher.update(part.encode("utf-8", errors="ignore"))
    return hasher.hexdigest()


class PostActionVerifier:
    """Verifies whether a dispatched GUI action produced an observable effect.

    Policies:
    - ``"off"``: bypasses verification and returns ``confirmed``.
    - ``"os_roi"``: checks OS predicates (focus, window title, A11y tree) and
      then compares ``roi_digest`` on a padded ``±40`` NORM1000 ROI around
      ``action.point``.
    - ``"os_then_decider"``: runs ``os_roi`` and escalates ``uncertain`` cases
      to a calibrated :class:`System1Decider`.
    """

    def __init__(
        self,
        *,
        policy: str = "os_roi",
        decider: Any = None,
        roi_pad: float = 40.0,
    ) -> None:
        norm_policy = str(policy or "os_roi").strip().lower()
        if norm_policy not in VALID_VERIFY_POLICIES:
            raise ValueError(
                f"Invalid PostActionVerifier policy {policy!r}; "
                f"expected one of {sorted(VALID_VERIFY_POLICIES)}"
            )
        self.policy = norm_policy
        self.decider = decider
        self.roi_pad = max(1.0, float(roi_pad))

    def verify(
        self,
        action: ComputerAction,
        *,
        before_frame: Optional[FrameEnvelope] = None,
        after_frame: Optional[FrameEnvelope] = None,
        before_a11y: Optional[A11yTree] = None,
        after_a11y: Optional[A11yTree] = None,
        before_window_title: str = "",
        after_window_title: str = "",
        before_app: str = "",
        after_app: str = "",
        instruction: str = "",
    ) -> VerificationVerdict:
        """Verify whether ``action`` took effect between before/after observations."""
        if self.policy == "off":
            return VerificationVerdict(
                status="confirmed",
                method="off",
                detail="verification_disabled",
                confidence=1.0,
            )

        # 1. OS predicates: focus, window title, A11y tree diff
        os_signals: List[str] = []
        if before_window_title and after_window_title and before_window_title != after_window_title:
            os_signals.append("window_title_changed")
        if before_app and after_app and before_app != after_app:
            os_signals.append("focus_changed")

        if before_a11y is not None and after_a11y is not None:
            if _focused_signature(before_a11y) != _focused_signature(after_a11y):
                if "focus_changed" not in os_signals:
                    os_signals.append("focus_changed")
            if _a11y_fingerprint(before_a11y) != _a11y_fingerprint(after_a11y):
                os_signals.append("a11y_changed")

        if os_signals:
            return VerificationVerdict(
                status="confirmed",
                method="os_predicate",
                detail=",".join(os_signals),
                confidence=0.95,
            )

        # 2. Padded ±40 NORM1000 ROI pixel digest around action.point
        roi = _padded_roi(action.point, pad=self.roi_pad)
        d_before = _frame_roi_digest(before_frame, roi)
        d_after = _frame_roi_digest(after_frame, roi)

        if d_before is not None and d_after is not None:
            if d_before != d_after:
                return VerificationVerdict(
                    status="confirmed",
                    method="roi_digest",
                    detail="roi_changed",
                    confidence=0.85,
                )
            verdict = VerificationVerdict(
                status="uncertain",
                method="roi_digest",
                detail="roi_unchanged",
                confidence=0.2,
            )
        else:
            verdict = VerificationVerdict(
                status="uncertain",
                method="none",
                detail="insufficient_evidence",
                confidence=0.0,
            )

        # 3. Escalate uncertain verdicts to System1Decider under os_then_decider
        if self.policy == "os_then_decider" and verdict.status == "uncertain" and self.decider is not None:
            prompt = (
                f"Did action '{action.verb}' "
                f"({instruction or action.text or action.key or action.target_ref or ''}) "
                "succeed? Answer yes or no."
            )
            try:
                res = self.decider.decide(prompt, field_name="verify")
            except Exception as exc:
                logger.warning("PostActionVerifier decider escalation failed: %s", exc)
                return VerificationVerdict(
                    status="uncertain",
                    method="decider",
                    detail=f"decider_error:{exc}",
                    confidence=0.0,
                )

            if getattr(res, "fail_closed", False):
                return VerificationVerdict(
                    status="uncertain",
                    method="decider",
                    detail="decider_fail_closed",
                    confidence=float(getattr(res, "probability", 0.0)),
                )

            sym = str(getattr(res, "symbol", "") or "").strip().lower()
            prob = float(getattr(res, "probability", 0.0))
            if sym in _POSITIVE_DECIDER_SYMBOLS:
                return VerificationVerdict(
                    status="confirmed",
                    method="decider",
                    detail=f"decider:{sym}",
                    confidence=prob,
                )
            if sym in _NEGATIVE_DECIDER_SYMBOLS:
                return VerificationVerdict(
                    status="contradicted",
                    method="decider",
                    detail=f"decider:{sym}",
                    confidence=prob,
                )
            return VerificationVerdict(
                status="uncertain",
                method="decider",
                detail=f"decider_unknown:{sym}",
                confidence=prob,
            )

        return verdict


__all__ = [
    "VALID_VERIFY_POLICIES",
    "VerificationVerdict",
    "PostActionVerifier",
]
