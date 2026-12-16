"""2-pass semantic + geometric AXDiffEngine, ScreenshotTriggerPolicy, and app history.

Implements:
- ``AXDiffEngine``: 2-pass semantic + geometric stable ID tracker with uniform
  vertical scroll-shift noise suppression, app-switch auto-reset, and compact
  untrusted-header diff serialization.
- ``ScreenshotTriggerPolicy``: skips redundant screenshots when the AX tree is
  already rich and interactive, and triggers vision capture when needed.
- ``ActiveApplicationHistory``: MRU non-self application tracker so agents
  launched from a terminal or PraisonAI HUD never self-target.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

from praisonaiagents.computer.protocols import (
    NORM_SCALE,
    A11yNode,
    A11yTree,
    NormRect,
)
from praisonai.computer.privacy import PRIVACY_UNTRUSTED_HEADER

logger = logging.getLogger(__name__)

# Interactive AX / ARIA / UIA roles counted toward viewport interactive area.
_INTERACTIVE_ROLES: frozenset[str] = frozenset(
    {
        "axbutton",
        "button",
        "axtextfield",
        "textfield",
        "textbox",
        "axtextarea",
        "textarea",
        "axsecuretextfield",
        "axsearchfield",
        "searchfield",
        "axlink",
        "link",
        "axcheckbox",
        "checkbox",
        "axradiobutton",
        "radiobutton",
        "axcombobox",
        "combobox",
        "axpopupbutton",
        "axmenubutton",
        "axmenuitem",
        "menuitem",
        "axtab",
        "tab",
        "axslider",
        "slider",
        "axswitch",
        "switch",
        "axincrementor",
        "axdisclosuretriangle",
        "axrow",
        "axcell",
        "axoutline",
        "axtable",
        "axlist",
        "listitem",
        "menuitemcheckbox",
        "menuitemradio",
        "spinbutton",
    }
)

_DEFAULT_SELF_APP_TOKENS: frozenset[str] = frozenset(
    {
        "praisonai",
        "praisonai-desktop",
        "praisonai desktop",
        "com.praisonai",
        "ai.praison",
    }
)


def _flatten_tree(tree: A11yTree) -> List[A11yNode]:
    flat: List[A11yNode] = []

    def _walk(nodes: Sequence[A11yNode]) -> None:
        for node in nodes:
            flat.append(node)
            if node.children:
                _walk(node.children)

    _walk(tree.nodes)
    return flat


def _semantic_key(node: A11yNode) -> str:
    return (
        f"{node.role}|{node.name}|{node.value}|"
        f"{int(bool(node.secure))}|{int(bool(node.enabled))}"
    )


def _bounds_str(bounds: Optional[NormRect]) -> str:
    if bounds is None:
        return ""
    return (
        f"{round(bounds.x, 1)},{round(bounds.y, 1)},"
        f"{round(bounds.width, 1)},{round(bounds.height, 1)}"
    )


def _full_signature(node: A11yNode) -> str:
    return (
        f"{_semantic_key(node)}|{_bounds_str(node.bounds)}|"
        f"{int(bool(node.focused))}"
    )


def _content_signature(node: A11yNode) -> str:
    return f"{_semantic_key(node)}|{int(bool(node.focused))}"


def _rect_iou(a: Optional[NormRect], b: Optional[NormRect]) -> float:
    if a is None or b is None:
        return 0.0
    ax0, ay0, ax1, ay1 = a.x, a.y, a.x + a.width, a.y + a.height
    bx0, by0, bx1, by1 = b.x, b.y, b.x + b.width, b.y + b.height
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.width) * max(0.0, a.height)
    area_b = max(0.0, b.width) * max(0.0, b.height)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _center_distance(a: Optional[NormRect], b: Optional[NormRect]) -> float:
    if a is None or b is None:
        return math.inf
    ca = a.center()
    cb = b.center()
    return math.hypot(ca.x - cb.x, ca.y - cb.y)


def _with_stable_id(node: A11yNode, ref_id: str) -> A11yNode:
    return A11yNode(
        ref_id=ref_id,
        role=node.role,
        name=node.name,
        value=node.value,
        bounds=node.bounds,
        enabled=node.enabled,
        focused=node.focused,
        secure=node.secure,
        pid=node.pid,
        children=(),
        subrole=node.subrole,
        help_text=node.help_text,
        dialog_text=node.dialog_text,
    )


def _format_node_line(node: A11yNode) -> str:
    parts: List[str] = [f"[{node.ref_id}]", node.role]
    if node.name:
        parts.append(f'"{node.name}"')
    if node.value and not node.secure:
        parts.append(f'val="{node.value}"')
    flags: List[str] = []
    if node.focused:
        flags.append("focused")
    if not node.enabled:
        flags.append("disabled")
    if node.secure:
        flags.append("secure")
    if flags:
        parts.append(f"({','.join(flags)})")
    if node.bounds is not None:
        b = node.bounds
        parts.append(
            f"@({int(round(b.x))},{int(round(b.y))},"
            f"{int(round(b.width))}x{int(round(b.height))})"
        )
    return " ".join(parts)


@dataclass(frozen=True)
class AXDiffResult:
    """Result of a 2-pass semantic + geometric accessibility tree diff."""

    is_full_snapshot: bool = False
    changed: bool = False
    added: Tuple[str, ...] = ()
    modified: Tuple[str, ...] = ()
    removed: Tuple[str, ...] = ()
    stable_nodes: Tuple[A11yNode, ...] = ()
    fingerprint: str = ""
    formatted_text: str = ""
    stable_id_to_ref: Tuple[Tuple[str, str], ...] = ()

    def resolve_ref_id(self, stable_id: str) -> str:
        """Map a tracked ``stable_id`` to the latest snapshot's live driver ``ref_id``."""
        for sid, ref_id in self.stable_id_to_ref:
            if sid == stable_id:
                return ref_id
        return stable_id

    def format_diff(self, *, app_name: str = "", pid: Optional[int] = None) -> str:
        """Return a compact, untrusted-header-prefixed diff summary."""
        if self.formatted_text:
            return self.formatted_text
        return format_diff(self, app_name=app_name, pid=pid)


def format_diff(
    result: AXDiffResult,
    *,
    app_name: str = "",
    pid: Optional[int] = None,
) -> str:
    """Serialize an ``AXDiffResult`` with ``PRIVACY_UNTRUSTED_HEADER`` prefix."""
    mode = "FULL" if result.is_full_snapshot else ("DIFF" if result.changed else "UNCHANGED")
    app_label = app_name or "unknown"
    pid_part = f" pid={pid}" if pid is not None else ""
    lines: List[str] = [
        PRIVACY_UNTRUSTED_HEADER,
        f"[{mode}] app={app_label}{pid_part} nodes={len(result.stable_nodes)}",
    ]

    by_id: Dict[str, A11yNode] = {n.ref_id: n for n in result.stable_nodes}
    if len(result.stable_id_to_ref) == len(result.stable_nodes):
        for (sid, _), node in zip(result.stable_id_to_ref, result.stable_nodes):
            by_id[sid] = node
    elif result.stable_id_to_ref:
        for sid, live_ref in result.stable_id_to_ref:
            node = by_id.get(live_ref)
            if node is not None:
                by_id[sid] = node
    if result.is_full_snapshot:
        for node in result.stable_nodes:
            lines.append(_format_node_line(node))
    elif not result.changed:
        lines.append("(no changes)")
    else:
        for sid in result.added:
            node = by_id.get(sid)
            lines.append(f"+ {_format_node_line(node)}" if node is not None else f"+ [{sid}]")
        for sid in result.modified:
            node = by_id.get(sid)
            lines.append(f"~ {_format_node_line(node)}" if node is not None else f"~ [{sid}]")
        for sid in result.removed:
            lines.append(f"- [{sid}]")

    return "\n".join(lines)


@dataclass
class _TrackedEntry:
    stable_id: str
    orig_ref_id: str
    node: A11yNode
    semantic_key: str
    content_sig: str
    full_sig: str


class AXDiffEngine:
    """2-pass semantic + geometric accessibility diff engine with stable IDs.

    - Pass 1 matches exact semantic ``signature_key`` (``role|name|value|secure|enabled``),
      breaking ties by center distance in ``NORM1000``.
    - Pass 2 matches remaining nodes with the same ``role`` plus either matching
      ``ref_id`` or geometric proximity (``IoU >= 0.35`` or center distance
      ``<= 28.0`` in ``NORM1000``), preserving stable IDs so text/value updates
      emit ``MODIFIED`` rather than ``REMOVED + ADDED``.
    - Suppresses uniform vertical scroll-shift noise when ``>= 60%`` of moved
      nodes share the same ``dy`` within ``±3`` and ``dx ≈ 0``.
    - Auto-resets to a full snapshot on app switch (``app_name`` or ``pid`` change).
    """

    def __init__(
        self,
        *,
        iou_threshold: float = 0.35,
        center_distance_threshold: float = 28.0,
        scroll_shift_ratio: float = 0.60,
        scroll_dy_tolerance: float = 3.0,
        scroll_dx_tolerance: float = 3.0,
        monotonic_ids: bool = False,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.center_distance_threshold = float(center_distance_threshold)
        self.scroll_shift_ratio = float(scroll_shift_ratio)
        self.scroll_dy_tolerance = float(scroll_dy_tolerance)
        self.scroll_dx_tolerance = float(scroll_dx_tolerance)
        self.monotonic_ids = bool(monotonic_ids)

        self._next_id: int = 1
        self._last_app_key: Optional[Tuple[Optional[int], str]] = None
        self._last_fingerprint: Optional[str] = None
        self._prev_entries: Dict[str, _TrackedEntry] = {}

    def _allocate_id(self, node: A11yNode, used_ids: Set[str]) -> str:
        raw_ref = (node.ref_id or "").strip()
        ephemeral = (not raw_ref) or raw_ref.startswith("ax-")
        if not self.monotonic_ids and not ephemeral and raw_ref not in used_ids:
            used_ids.add(raw_ref)
            return raw_ref
        while True:
            candidate = f"e{self._next_id}"
            self._next_id += 1
            if candidate not in used_ids:
                used_ids.add(candidate)
                return candidate

    @staticmethod
    def _fingerprint(entries: Dict[str, _TrackedEntry]) -> str:
        hasher = hashlib.blake2b(digest_size=12)
        for sid in sorted(entries):
            hasher.update(sid.encode("utf-8", errors="ignore"))
            hasher.update(b"=")
            hasher.update(entries[sid].full_sig.encode("utf-8", errors="ignore"))
            hasher.update(b"\n")
        return hasher.hexdigest()

    def _suppress_scroll_shifts(
        self,
        matched_pairs: List[Tuple[_TrackedEntry, A11yNode, str]],
    ) -> Set[str]:
        """Return stable_ids whose only change is a uniform vertical scroll shift."""
        moved: List[Tuple[str, float, float]] = []
        for prev_entry, curr_node, sid in matched_pairs:
            if prev_entry.content_sig != _content_signature(curr_node):
                continue
            if prev_entry.node.bounds is None or curr_node.bounds is None:
                continue
            pc = prev_entry.node.bounds.center()
            cc = curr_node.bounds.center()
            dx = cc.x - pc.x
            dy = cc.y - pc.y
            if abs(dx) > 0.5 or abs(dy) > 0.5:
                moved.append((sid, dx, dy))

        if len(moved) < 2:
            return set()

        # Find largest cluster sharing dy within ±scroll_dy_tolerance and |dx| <= scroll_dx_tolerance.
        best_cluster: List[str] = []
        for _, dx0, dy0 in moved:
            if abs(dx0) > self.scroll_dx_tolerance or abs(dy0) <= 0.5:
                continue
            cluster = [
                sid
                for sid, dx, dy in moved
                if abs(dx) <= self.scroll_dx_tolerance
                and abs(dy - dy0) <= self.scroll_dy_tolerance
            ]
            if len(cluster) > len(best_cluster):
                best_cluster = cluster

        if len(best_cluster) >= 2 and (len(best_cluster) / len(moved)) >= self.scroll_shift_ratio:
            return set(best_cluster)
        return set()

    def diff(self, tree: A11yTree) -> AXDiffResult:
        """Compare ``tree`` against the prior snapshot in two passes."""
        curr_app_key: Tuple[Optional[int], str] = (tree.pid, tree.app_name or "")
        app_switched = (
            self._last_app_key is not None
            and curr_app_key != self._last_app_key
        )
        if app_switched:
            logger.debug(
                "AXDiffEngine app switch %r -> %r: emitting full snapshot",
                self._last_app_key,
                curr_app_key,
            )
            self._prev_entries = {}
            self._last_fingerprint = None

        is_full = self._last_fingerprint is None
        flat_nodes = _flatten_tree(tree)
        self._last_app_key = curr_app_key

        prev_by_id = self._prev_entries
        unmatched_prev: Set[str] = set(prev_by_id.keys())
        assigned: Dict[int, str] = {}
        matched_pairs: List[Tuple[_TrackedEntry, A11yNode, str]] = []

        # Pass 1: exact semantic signature_key match (ties broken by center distance).
        prev_by_sem: Dict[str, List[str]] = {}
        for sid, entry in prev_by_id.items():
            prev_by_sem.setdefault(entry.semantic_key, []).append(sid)

        for idx, node in enumerate(flat_nodes):
            skey = _semantic_key(node)
            candidates = [
                sid for sid in prev_by_sem.get(skey, ()) if sid in unmatched_prev
            ]
            if not candidates:
                continue

            def _p1_score(sid: str) -> Tuple[int, float, str]:
                pe = prev_by_id[sid]
                ref_miss = 0 if (node.ref_id and node.ref_id in (pe.orig_ref_id, sid)) else 1
                dist = _center_distance(node.bounds, pe.node.bounds)
                if math.isinf(dist):
                    dist = 0.0 if ref_miss == 0 else 1e9
                return (ref_miss, dist, sid)

            best_sid = min(candidates, key=_p1_score)
            unmatched_prev.remove(best_sid)
            assigned[idx] = best_sid
            matched_pairs.append((prev_by_id[best_sid], node, best_sid))

        # Pass 2: same role + (matching ref_id OR IoU >= 0.35 OR center distance <= 28.0).
        unmatched_curr = [i for i in range(len(flat_nodes)) if i not in assigned]
        if unmatched_curr and unmatched_prev:
            candidate_edges: List[Tuple[int, float, float, int, str]] = []
            for idx in unmatched_curr:
                node = flat_nodes[idx]
                for sid in unmatched_prev:
                    pe = prev_by_id[sid]
                    if pe.node.role != node.role:
                        continue
                    ref_match = bool(
                        node.ref_id and node.ref_id in (pe.orig_ref_id, sid)
                    )
                    iou = _rect_iou(node.bounds, pe.node.bounds)
                    dist = _center_distance(node.bounds, pe.node.bounds)
                    geo_match = (
                        iou >= self.iou_threshold
                        or dist <= self.center_distance_threshold
                    )
                    if not (ref_match or geo_match):
                        continue
                    # Lower tuple sorts first: ref_match first, then highest IoU, then lowest dist.
                    candidate_edges.append(
                        (0 if ref_match else 1, -iou, dist if not math.isinf(dist) else 1e9, idx, sid)
                    )

            candidate_edges.sort()
            used_curr: Set[int] = set()
            for _, _, _, idx, sid in candidate_edges:
                if idx in used_curr or sid not in unmatched_prev:
                    continue
                used_curr.add(idx)
                unmatched_prev.remove(sid)
                assigned[idx] = sid
                matched_pairs.append((prev_by_id[sid], flat_nodes[idx], sid))

        # Allocate stable IDs for newly added nodes.
        used_ids: Set[str] = set(assigned.values()) | set(prev_by_id.keys())
        added_ids: List[str] = []
        for idx, node in enumerate(flat_nodes):
            if idx not in assigned:
                sid = self._allocate_id(node, used_ids)
                assigned[idx] = sid
                added_ids.append(sid)

        removed_ids = sorted(unmatched_prev)

        # Suppress uniform vertical scroll-shift noise on matched nodes.
        scroll_suppressed = self._suppress_scroll_shifts(matched_pairs)

        modified_ids: List[str] = []
        for prev_entry, curr_node, sid in matched_pairs:
            if sid in scroll_suppressed:
                continue
            if _full_signature(curr_node) != prev_entry.full_sig:
                modified_ids.append(sid)

        new_entries: Dict[str, _TrackedEntry] = {}
        stable_nodes_list: List[A11yNode] = []
        sid_to_ref: List[Tuple[str, str]] = []
        for idx, node in enumerate(flat_nodes):
            sid = assigned[idx]
            # Always adopt the latest snapshot's live driver ref_id (e.g. macOS
            # snapshot-scoped ``ax-<pid>-s<snap>-n<idx>``) so callers receive an
            # actionable ref while ``sid`` keeps diff identity stable across turns.
            live_ref_id = (node.ref_id or "").strip() or sid
            snode = _with_stable_id(node, live_ref_id)
            stable_nodes_list.append(snode)
            sid_to_ref.append((sid, live_ref_id))
            new_entries[sid] = _TrackedEntry(
                stable_id=sid,
                orig_ref_id=live_ref_id,
                node=snode,
                semantic_key=_semantic_key(snode),
                content_sig=_content_signature(snode),
                full_sig=_full_signature(snode),
            )

        fp = self._fingerprint(new_entries)
        added_t = tuple(sorted(added_ids))
        modified_t = tuple(sorted(modified_ids))
        removed_t = tuple(removed_ids)
        sid_to_ref_t = tuple(sid_to_ref)

        if not is_full and not added_t and not modified_t and not removed_t:
            # No meaningful change (identical tree or scroll-noise suppressed).
            self._prev_entries = new_entries
            if not scroll_suppressed:
                fp = self._last_fingerprint or fp
            else:
                self._last_fingerprint = fp
            res = AXDiffResult(
                is_full_snapshot=False,
                changed=False,
                added=(),
                modified=(),
                removed=(),
                stable_nodes=tuple(stable_nodes_list),
                fingerprint=fp,
                stable_id_to_ref=sid_to_ref_t,
            )
            formatted = format_diff(res, app_name=tree.app_name, pid=tree.pid)
            return AXDiffResult(
                is_full_snapshot=res.is_full_snapshot,
                changed=res.changed,
                added=res.added,
                modified=res.modified,
                removed=res.removed,
                stable_nodes=res.stable_nodes,
                fingerprint=res.fingerprint,
                formatted_text=formatted,
                stable_id_to_ref=res.stable_id_to_ref,
            )

        self._prev_entries = new_entries
        self._last_fingerprint = fp
        changed = bool(is_full or added_t or modified_t or removed_t)
        res = AXDiffResult(
            is_full_snapshot=is_full,
            changed=changed,
            added=added_t,
            modified=modified_t,
            removed=removed_t,
            stable_nodes=tuple(stable_nodes_list),
            fingerprint=fp,
            stable_id_to_ref=sid_to_ref_t,
        )
        formatted = format_diff(res, app_name=tree.app_name, pid=tree.pid)
        return AXDiffResult(
            is_full_snapshot=res.is_full_snapshot,
            changed=res.changed,
            added=res.added,
            modified=res.modified,
            removed=res.removed,
            stable_nodes=res.stable_nodes,
            fingerprint=res.fingerprint,
            formatted_text=formatted,
            stable_id_to_ref=res.stable_id_to_ref,
        )

    def reset(self) -> None:
        self._next_id = 1
        self._last_app_key = None
        self._last_fingerprint = None
        self._prev_entries = {}


def _union_area_norm(rects: Sequence[NormRect]) -> float:
    """Compute exact union area of clamped ``NormRect`` boxes in ``NORM1000^2`` units."""
    clean = [
        (r.x, r.y, r.x + r.width, r.y + r.height)
        for r in (rect.clamped() for rect in rects)
        if r.width > 0.0 and r.height > 0.0
    ]
    if not clean:
        return 0.0
    xs = sorted({x for x0, _, x1, _ in clean for x in (x0, x1)})
    total = 0.0
    for i in range(len(xs) - 1):
        x_left, x_right = xs[i], xs[i + 1]
        dx = x_right - x_left
        if dx <= 0.0:
            continue
        intervals = sorted(
            (y0, y1) for x0, y0, x1, y1 in clean if x0 <= x_left and x1 >= x_right
        )
        if not intervals:
            continue
        cur_y0, cur_y1 = intervals[0]
        covered_y = 0.0
        for y0, y1 in intervals[1:]:
            if y0 <= cur_y1:
                if y1 > cur_y1:
                    cur_y1 = y1
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        total += dx * covered_y
    return total


class ScreenshotTriggerPolicy:
    """Policy deciding whether a screenshot is necessary or can be skipped.

    Skips redundant vision frames when the AX tree is rich and covers enough
    interactive viewport area; never captures while OS secure input is active.
    """

    def __init__(
        self,
        *,
        sparse_node_threshold: int = 5,
        no_change_threshold: int = 2,
        min_interactive_area_ratio: float = 0.22,
    ) -> None:
        self.sparse_node_threshold = int(sparse_node_threshold)
        self.no_change_threshold = int(no_change_threshold)
        self.min_interactive_area_ratio = float(min_interactive_area_ratio)

    def interactive_area_ratio(self, tree: Optional[A11yTree]) -> float:
        """Return fraction of ``NORM1000`` viewport covered by interactive nodes."""
        if tree is None:
            return 0.0
        rects: List[NormRect] = []
        for node in _flatten_tree(tree):
            if node.bounds is None:
                continue
            role = (node.role or "").strip().lower()
            if role in _INTERACTIVE_ROLES:
                rects.append(node.bounds)
        area = _union_area_norm(rects)
        return min(1.0, area / (NORM_SCALE * NORM_SCALE))

    def reason(
        self,
        tree: Optional[A11yTree],
        *,
        model_requested: bool = False,
        consecutive_no_change: int = 0,
        secure_input_active: bool = False,
    ) -> Optional[str]:
        """Return the trigger reason string, or ``None`` to skip screenshot."""
        if secure_input_active:
            return None
        if model_requested:
            return "model_request"
        if consecutive_no_change >= self.no_change_threshold:
            return "no_change_fallback"
        nodes = _flatten_tree(tree) if tree is not None else []
        if len(nodes) < self.sparse_node_threshold:
            return "sparse_ax_tree"
        if self.interactive_area_ratio(tree) < self.min_interactive_area_ratio:
            return "visual_context"
        return None


class ActiveApplicationHistory:
    """Tracks MRU non-self active applications to avoid self-targeting HUD/CLI."""

    def __init__(
        self,
        max_entries: int = 8,
        *,
        self_pid: Optional[int] = None,
        extra_excluded_names: Sequence[str] = (),
    ) -> None:
        if max_entries <= 0:
            raise ValueError(f"max_entries must be positive, got {max_entries!r}")
        self.max_entries = int(max_entries)
        self._self_pid: int = os.getpid() if self_pid is None else int(self_pid)
        self._excluded_tokens: frozenset[str] = frozenset(
            {
                *_DEFAULT_SELF_APP_TOKENS,
                *(n.strip().lower() for n in extra_excluded_names if n and n.strip()),
            }
        )
        self._entries: Deque[Tuple[Optional[int], str]] = deque(maxlen=self.max_entries)

    def is_self_app(
        self,
        pid: Optional[int],
        app_name: str = "",
        bundle_id: str = "",
    ) -> bool:
        """Return True if ``(pid, app_name, bundle_id)`` identifies our own process/app."""
        if pid is not None and int(pid) == self._self_pid:
            return True
        name_low = (app_name or "").strip().lower()
        bundle_low = (bundle_id or "").strip().lower()
        for token in self._excluded_tokens:
            if name_low and (name_low == token or token in name_low):
                return True
            if bundle_low and (bundle_low == token or token in bundle_low):
                return True
        return False

    def record(
        self,
        pid: Optional[int],
        app_name: str,
        bundle_id: str = "",
    ) -> bool:
        """Record an active application if it is not self. Returns True if recorded."""
        cleaned_name = (app_name or "").strip()
        if pid is None and not cleaned_name:
            return False
        if self.is_self_app(pid, cleaned_name, bundle_id):
            return False

        entry = (int(pid) if pid is not None else None, cleaned_name)
        # Deduplicate by (pid, lower_name) and move to MRU front.
        key = (entry[0], cleaned_name.lower())
        filtered = [
            item
            for item in self._entries
            if (item[0], item[1].lower()) != key
        ]
        self._entries.clear()
        self._entries.append(entry)
        for item in filtered[: self.max_entries - 1]:
            self._entries.append(item)
        return True

    def most_recent(self) -> Optional[Tuple[Optional[int], str]]:
        """Return the most recently active non-self ``(pid, app_name)``."""
        return self._entries[0] if self._entries else None

    def entries(self) -> Tuple[Tuple[Optional[int], str], ...]:
        """Return all tracked non-self apps in MRU order (newest first)."""
        return tuple(self._entries)

    def clear(self) -> None:
        self._entries.clear()


__all__ = [
    "AXDiffResult",
    "AXDiffEngine",
    "format_diff",
    "ScreenshotTriggerPolicy",
    "ActiveApplicationHistory",
]
