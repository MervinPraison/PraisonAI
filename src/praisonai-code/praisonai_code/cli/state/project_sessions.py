"""
Project-scoped session management for CLI.

Provides session continuity within project boundaries.
"""

import json
import logging
import os
import threading
import time
from datetime import datetime
from math import isclose
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

from praisonaiagents.session.store import DefaultSessionStore
from ..utils.project import (
    get_legacy_project_id,
    get_project_id,
    get_project_name,
    get_project_sessions_dir,
)


def _migrate_legacy_sessions(new_dir: Path, legacy_dir: Path) -> None:
    """Copy pre-existing path-scoped sessions into the new identity directory.

    When the project id resolver switches from the legacy resolved-path hash to
    a git-aware identity, previously created sessions live under the old
    ``projects/<legacy_hash>`` directory. Transparently migrate them (copy, not
    move, so nothing is lost if both ids ever resolve concurrently) so
    ``--continue``/``session list``/``session resume`` keep working after a repo
    gains a remote/commit or is relocated (Issue #2917). Best-effort.
    """
    try:
        if not legacy_dir.exists() or legacy_dir == new_dir:
            return
        import shutil

        new_dir.mkdir(parents=True, exist_ok=True)
        legacy = DefaultSessionStore(session_dir=str(legacy_dir), retention="keep_all")
        for entry in list(legacy_dir.glob("*.json")):
            if (new_dir / entry.name).exists():
                continue
            # Reading the session puts messages kept after a failed write back. It can
            # also rename the file, so all are read before the first one is copied.
            try:
                legacy.get_session(json.loads(entry.read_text(encoding="utf-8"))["session_id"])
            except Exception:  # an unreadable file is still copied
                pass
        for entry in legacy_dir.iterdir():
            if not entry.is_file():
                continue
            target = new_dir / entry.name
            if target.exists():
                continue
            shutil.copy2(entry, target)
    except Exception:
        pass


class ProjectSessionStore(DefaultSessionStore):
    """
    Project-scoped session store.
    
    Extends DefaultSessionStore to scope sessions to the current project.
    """
    
    def __init__(self, project_path: Optional[str] = None, **kwargs):
        """
        Initialize project-scoped session store.
        
        Args:
            project_path: Project root path (defaults to cwd)
            **kwargs: Additional arguments for DefaultSessionStore
        """
        self.project_path = project_path
        self.project_id = get_project_id(project_path)
        self.project_name = get_project_name(project_path)
        
        # Use project-specific session directory, built from the id resolved
        # above rather than resolving the project identity a second time.
        from praisonaiagents.paths import get_sessions_dir

        project_session_dir = get_sessions_dir() / f"projects/{self.project_id}"

        # Discoverability for pre-existing path-scoped sessions: if the resolved
        # (git-aware) id differs from the legacy resolved-path hash and only the
        # legacy directory holds sessions, migrate them so no history is lost
        # (Issue #2917).
        try:
            legacy_id = get_legacy_project_id(project_path)
            if legacy_id != self.project_id:
                legacy_dir = get_sessions_dir() / f"projects/{legacy_id}"
                _migrate_legacy_sessions(Path(project_session_dir), legacy_dir)
        except Exception:
            pass

        super().__init__(
            session_dir=str(project_session_dir),
            **kwargs
        )
    
    def get_last_session_id(self) -> Optional[str]:
        """
        Get the most recent session ID for this project.
        
        Returns:
            Session ID of the most recent session, or None if no sessions exist
        """
        sessions = self.list_sessions(limit=1)
        return sessions[0].get("session_id") if sessions else None
    
    def get_project_info(self) -> dict:
        """
        Get project information.
        
        Returns:
            Dictionary with project details
        """
        return {
            "project_id": self.project_id,
            "project_name": self.project_name,
            "project_path": self.project_path or str(Path.cwd()),
            "session_dir": self.session_dir,
        }


def get_project_session_store(project_path: Optional[str] = None, project_id: Optional[str] = None) -> ProjectSessionStore:
    """
    Get a project-scoped session store.
    
    Args:
        project_path: Project root path (defaults to cwd)
        project_id: Specific project ID to use (if provided, creates store for that project)
        
    Returns:
        ProjectSessionStore instance
    """
    if project_id:
        # Create store for specific project ID
        from praisonaiagents.paths import get_sessions_dir
        project_session_dir = get_sessions_dir() / f"projects/{project_id}"
        # Use DefaultSessionStore directly with the specific directory
        from praisonaiagents.session.store import DefaultSessionStore
        return DefaultSessionStore(session_dir=str(project_session_dir))
    else:
        # Use current project
        return ProjectSessionStore(project_path)


def session_exists_anywhere(session_id: str, project_path: Optional[str] = None) -> bool:
    """Return True if a session exists in the project store or global store.

    Resume must work regardless of whether the session was created via the
    project-scoped ``run --continue`` path or the global default store (e.g.
    sessions created by the gateway or interactive TUI). This mirrors the
    lookup semantics of ``rehydrate_session`` (Issue #2274).
    """
    for store in canonical_cli_stores(project_path):
        try:
            if store.session_exists(session_id):
                return True
        except Exception:
            continue
    return False


def _is_root_session(session: Dict[str, Any]) -> bool:
    """Return True when ``session`` is a root (not a sub-agent child) session.

    ``--continue`` must resolve to the last *root* conversation the user was in,
    never a sub-agent/forked child. Children are marked in metadata with a
    ``parent_id``/``parent_session_id`` (hierarchy/fork) so we skip those.
    """
    metadata = session.get("metadata") if isinstance(session.get("metadata"), dict) else {}
    for key in ("parent_id", "parent_session_id"):
        if session.get(key) or (metadata or {}).get(key):
            return False
    return True


def find_last_session(
    project_path: Optional[str] = None,
    limit: int = 50,
) -> Optional[str]:
    """
    Find the last session ID for the current project.

    Searches the project-scoped store **and** the global default store so
    ``--continue`` resolves to the genuinely most-recent session regardless of
    how it was created (``run``, ``chat``, interactive, gateway, API, or a bare
    core ``Agent(session_id=...)``). Resolves to the most recent **root**
    session, never a sub-agent/forked child (Issue #2655).

    Args:
        project_path: Project root path (defaults to cwd)
        limit: Per-store window size when scanning each store's sessions.

    Returns:
        Session ID or None if no sessions exist
    """
    # Reuse the merged+de-duplicated view so list ⇔ continue stay consistent:
    # a session id living in both stores appears once, and the freshest record
    # wins (mirrors ``list_project_sessions``; Issue #2655).
    candidates = list_project_sessions(project_path, limit=limit)

    if not candidates:
        return None

    # Prefer root sessions; only fall back to children if nothing else exists so
    # a project with only forked/sub-agent sessions still resumes something.
    roots = [s for s in candidates if _is_root_session(s)]
    pool = roots or candidates

    # ``list_project_sessions`` already returns most-recent first.
    top = pool[0]
    return top.get("session_id") or top.get("id")


def _recency_key(row: Dict[str, Any]) -> float:
    """Epoch seconds for a session row's ``updated_at`` (``created_at`` fallback).

    The core store writes UTC-aware ISO strings while the interactive TUI's
    unified store writes naive *local* time into the same sessions root, so a
    raw string compare mis-orders ``run`` vs ``chat`` sessions in any non-UTC
    timezone and ``--continue`` resumes the wrong conversation. Naive values are
    read as local time, matching how they were written.
    """
    value = row.get("updated_at") or row.get("created_at")
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str) or not value:
        return 0.0
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (ValueError, OverflowError, OSError):
        return 0.0


def list_project_sessions(
    project_path: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """List sessions visible to ``--continue`` for the current project.

    Merges the project-scoped store and the global default store (the same
    stores ``find_last_session``/``rehydrate_session`` search), de-duplicates by
    session id, and returns the most-recently-updated first so that anything
    resumable is also listable (Issue #2655).
    """
    merged: Dict[str, Dict[str, Any]] = {}

    for store in canonical_cli_stores(project_path):
        try:
            rows = store.list_sessions(limit=limit) or []
        except Exception:
            continue
        for row in rows:
            sid = row.get("session_id") or row.get("id")
            if not sid:
                continue
            existing = merged.get(sid)
            # Keep the freshest record when the same id lives in both stores.
            if existing is None or _recency_key(row) > _recency_key(existing):
                merged[sid] = row

    sessions = list(merged.values())
    sessions.sort(key=_recency_key, reverse=True)
    return sessions[:limit]


def find_session_model(
    session_id: str, project_path: Optional[str] = None
) -> Optional[str]:
    """Return the model a resumable session was created / last run with.

    Searches the canonical CLI stores (project-scoped first, then global) in the
    same order as ``rehydrate_session``/``find_last_session`` and returns the
    first recorded model, so ``--continue``/``--session`` can restore the model
    the conversation was running instead of re-resolving the current default
    (Issue #3685). Returns ``None`` when no model was ever recorded, letting the
    caller fall back to normal default resolution.
    """
    if not session_id:
        return None
    for store in canonical_cli_stores(project_path):
        try:
            if not store.session_exists(session_id):
                continue
            model = store.get_session_model(session_id)
        except Exception:
            continue
        if isinstance(model, str) and model:
            return model
    return None


def find_session_reasoning_effort(
    session_id: str, project_path: Optional[str] = None
) -> Optional[str]:
    """Return the reasoning effort a resumable session was last run with.

    Mirrors :func:`find_session_model`: searches the canonical CLI stores in the
    same order and returns the first recorded graded effort so
    ``--continue``/``--session`` can restore it alongside the model (Issue #4452).
    Returns ``None`` when none was recorded, letting the caller fall back to the
    default / per-invocation value.
    """
    if not session_id:
        return None
    for store in canonical_cli_stores(project_path):
        try:
            if not store.session_exists(session_id):
                continue
            effort = store.get_session_reasoning_effort(session_id)
        except Exception:
            continue
        if isinstance(effort, str) and effort:
            return effort
    return None


def build_cli_memory_config(
    session_id: Optional[str] = None,
    auto_save: Optional[str] = None,
):
    """Build MemoryConfig for ``praison run`` project-scoped session continuity."""
    if not session_id and not auto_save:
        return None

    from praisonaiagents import MemoryConfig

    sid = session_id or auto_save
    return MemoryConfig(session_id=sid, auto_save=auto_save, history=True)


def apply_cli_session_continuity(
    agent, session_id: str, project_path: Optional[str] = None,
    auto_save: Optional[str] = None, *, persist: bool = True,
) -> None:
    """Restore prior history and optionally wire the agent to write through."""
    store = get_project_session_store(project_path)
    if persist:
        agent._session_store = store
        agent._session_id = session_id
        agent._history_enabled = True
        agent._history_session_id = session_id
        if auto_save is not None:
            agent.auto_save = auto_save

    history = store.get_chat_history(session_id) or []
    if history:
        # Restore by position, not by content. Two identical user turns (e.g. a
        # bare "yes" confirmation repeated across steps) are two distinct turns;
        # a content-based filter silently deletes legitimate repeats and hands
        # the model a conversation that never happened (Issue #4243). Only skip
        # restoration when the stored history is already present verbatim as a
        # prefix of chat_history, so a double-injection does not duplicate it.
        stored = [
            {"role": msg["role"], "content": msg["content"]} for msg in history
        ]
        current = [
            {"role": m.get("role"), "content": m.get("content")}
            for m in agent.chat_history[: len(stored)]
        ]
        if current != stored:
            agent.chat_history.extend(stored)
        agent._auto_save_last_index = len(agent.chat_history)

    if not persist:
        return

    # Persist model/agent so a later resume is deterministic regardless of the
    # flags/config in effect at resume time (Issue #2274).
    try:
        model = getattr(agent, "llm", None)
        fields = {"agent_name": getattr(agent, "name", None)}
        if isinstance(model, str):
            fields["model"] = model
        else:
            # Object-based LLM configs (e.g. a LiteLLM instance) expose the
            # model name via a `model` attribute; persist it when available so
            # resume stays deterministic for non-string configs (Issue #2274).
            model_name = getattr(model, "model", None)
            if isinstance(model_name, str):
                fields["model"] = model_name
        # Persist the graded reasoning effort alongside the model so a resume can
        # restore the effort the conversation was running (Issue #4452), mirroring
        # the model-persist precedent (Issue #3685). The agent's setter already
        # normalises to a portable graded level, so record it only when set.
        effort = getattr(agent, "reasoning_effort", None)
        if isinstance(effort, str) and effort:
            fields["reasoning_effort"] = effort
        store.update_session_metadata(session_id, **fields)
    except Exception:
        pass

    agent._session_store_initialized = True


def _empty_usage() -> Dict[str, Any]:
    """A zeroed cumulative-usage record."""
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_tokens": 0,
        "total_tokens": 0,
        "cost": 0.0,
        "requests": 0,
    }


def _store_has_usage(store, session_id: str) -> bool:
    """Return True if ``store``'s record for ``session_id`` carries usage data."""
    try:
        data = store.get_session(session_id)
        metadata = dict(getattr(data, "metadata", {}) or {})
    except Exception:
        return False
    if isinstance(metadata.get("usage"), dict):
        return True
    return isinstance(metadata.get("total_tokens"), (int, float)) or isinstance(
        metadata.get("cost"), (int, float)
    )


def _resolve_usage_store(session_id: str, project_path: Optional[str] = None):
    """Return the store that actually holds ``session_id``'s usage.

    Mirrors ``rehydrate_session``'s search order (project-scoped store first,
    then the global default store) so usage reads/writes target the same record
    that resume restored from, rather than always defaulting to the current
    project store (Issue #2421).

    Resuming a globally-stored session writes a project-side shadow record via
    ``apply_cli_session_continuity`` before usage is accumulated. To avoid
    splitting cumulative totals across stores, prefer the store whose record
    already carries usage metadata; fall back to plain existence order
    otherwise. Returns ``None`` if no store has the session.
    """
    candidates = []
    for candidate in canonical_cli_stores(project_path):
        try:
            if candidate.session_exists(session_id):
                candidates.append(candidate)
        except Exception:
            continue

    if not candidates:
        return None
    for candidate in candidates:
        if _store_has_usage(candidate, session_id):
            return candidate
    return candidates[0]


def _get_default_store():
    """Lazily resolve the global default session store (best-effort)."""
    try:
        from praisonaiagents.session.store import get_default_session_store

        return get_default_session_store()
    except Exception:
        return None


def canonical_cli_stores(project_path: Optional[str] = None) -> List[Any]:
    """Return the canonical CLI session stores, project-scoped first then global.

    Single source of truth for "which stores back a CLI session" so that
    ``list``/``--continue``/``resume`` (via :func:`list_project_sessions` and
    :func:`find_last_session`) and ``show``/``delete``/``export`` (via
    ``session_resolver``) enumerate the *same* stores in the *same* order by
    construction, instead of each maintaining its own copy of that list
    (Issue #3201). Unresolvable stores are skipped (best-effort).
    """
    stores: List[Any] = []
    for resolve in (
        lambda: get_project_session_store(project_path),
        _get_default_store,
    ):
        try:
            store = resolve()
        except Exception:
            continue
        if store is not None:
            stores.append(store)
    return stores


def read_session_usage(
    session_id: str, project_path: Optional[str] = None
) -> Dict[str, Any]:
    """Read the persisted cumulative usage totals for a session.

    Returns a dict with ``input_tokens``/``output_tokens``/``cached_tokens``/
    ``total_tokens``/``cost``/``requests``. Missing values default to zero so
    callers can render a total even for never-tracked sessions (Issue #2421).
    """
    usage = _empty_usage()
    store = _resolve_usage_store(session_id, project_path)
    if store is None:
        return usage
    try:
        data = store.get_session(session_id)
        metadata = dict(getattr(data, "metadata", {}) or {})
    except Exception:
        return usage

    stored = metadata.get("usage")
    if isinstance(stored, dict):
        for key in usage:
            if isinstance(stored.get(key), (int, float)):
                usage[key] = stored[key]
    # Back-compat with the flat fields surfaced by list_sessions/to_dict.
    if not usage["total_tokens"] and isinstance(metadata.get("total_tokens"), (int, float)):
        usage["total_tokens"] = metadata["total_tokens"]
    stored_cost = stored.get("cost") if isinstance(stored, dict) else None
    if not isinstance(stored_cost, (int, float)) and isinstance(metadata.get("cost"), (int, float)):
        usage["cost"] = metadata["cost"]
    return usage


def _flat_totals(session_id: str, project_path: Optional[str] = None) -> Dict[str, Any]:
    """The ``total_tokens`` and ``cost`` of a session, which agents add to after every turn."""
    try:
        data = _resolve_usage_store(session_id, project_path).get_session(session_id)
        metadata = getattr(data, "metadata", None) or {}
    except Exception:
        metadata = {}
    return {
        key: metadata[key] if isinstance(metadata.get(key), (int, float)) else 0
        for key in ("total_tokens", "cost")
    }


def format_usage_footer(usage: Dict[str, Any]) -> str:
    """Render a compact one-line usage footer, e.g.
    ``1,240 in / 3,980 out · $0.0140``.
    """
    usage = usage or _empty_usage()
    in_tok = int(usage.get("input_tokens", 0) or 0)
    out_tok = int(usage.get("output_tokens", 0) or 0)
    cost = float(usage.get("cost", 0.0) or 0.0)
    return f"{in_tok:,} in / {out_tok:,} out \u00b7 ${cost:.4f}"


def accumulate_session_usage(
    session_id: str,
    model: Optional[str] = None,
    project_path: Optional[str] = None,
    *,
    agent_saves_totals: bool = True,
    persist: bool = True,
) -> Dict[str, Any]:
    """Accumulate the global token collector's usage into a session record.

    Reads per-call token usage already aggregated by
    ``praisonaiagents.telemetry.token_collector`` for this run, prices it via
    the CLI cost tracker, and merges the deltas into the session's persisted
    ``usage`` metadata so cumulative ``cost``/``tokens`` survive resume
    (Issue #2421). Also mirrors flat ``total_tokens``/``cost`` fields that
    ``list_sessions`` already surfaces.

    Pass ``agent_saves_totals=False`` when the run's agents do not write their
    own totals to this session, as in YAML runs: earlier totals are then real.
    Pass ``persist=False`` (e.g. ``--no-save``) to compute the in-memory usage
    totals for display without mutating the on-disk session store.

    Best-effort: any failure leaves the session untouched and returns the
    current (possibly unchanged) totals.
    """
    if persist:
        _flush_tool_stats(session_id, project_path)
    else:
        reset_tool_stats()
    current = read_session_usage(session_id, project_path)
    try:
        from praisonaiagents.telemetry.token_collector import get_token_collector

        summary = get_token_collector().get_session_summary()
    except Exception:
        return current

    totals = (summary or {}).get("total_metrics") or {}
    delta_in = int(totals.get("input_tokens", 0) or 0)
    delta_out = int(totals.get("output_tokens", 0) or 0)
    delta_cached = int(totals.get("cached_tokens", 0) or 0)
    delta_total = int(totals.get("total_tokens", 0) or 0)
    delta_requests = int((summary or {}).get("total_interactions", 0) or 0)

    if not (delta_in or delta_out or delta_total):
        return current

    delta_cost = 0.0
    full_rate_cost = 0.0
    try:
        from ..features.cost_tracker import get_pricing

        # Price per-model when the collector breaks usage down by model so
        # multi-model runs persist the correct cost; fall back to the
        # CLI-selected model otherwise (Issue #2421).
        by_model = (summary or {}).get("by_model") or {model: totals}
        for model_name, metrics in by_model.items():
            pricing = get_pricing(model_name or model or "default")
            metrics = metrics or {}
            input_tokens = int(metrics.get("input_tokens", 0) or 0)
            output_tokens = int(metrics.get("output_tokens", 0) or 0)
            cached_tokens = int(metrics.get("cached_tokens", 0) or 0)
            delta_cost += pricing.calculate_cost(input_tokens, output_tokens, cached_tokens)
            full_rate_cost += pricing.calculate_cost(input_tokens, output_tokens)
    except Exception:
        delta_cost = 0.0
        full_rate_cost = 0.0

    # A session without a ``usage`` record only has the flat totals. The agent
    # has added this run to them after every turn (an older SDK has replaced
    # them with it), so adding it again would count it twice.
    effective_agent_saves = agent_saves_totals and persist
    run_total = delta_total or (delta_in + delta_out)
    has_usage_record = any(
        current[key] for key in ("input_tokens", "output_tokens", "requests")
    )
    if effective_agent_saves and not has_usage_record:
        # Replace a matching full-rate estimate when the collector has a
        # discount. Other higher costs can be the provider's own figure.
        matches_full_rate_estimate = (
            current["total_tokens"] == run_total
            and delta_cost < full_rate_cost
            and isclose(current["cost"], full_rate_cost, rel_tol=0.0, abs_tol=5e-7)
        )
        if not matches_full_rate_estimate:
            delta_cost = max(delta_cost, current["cost"])
        run_total = max(run_total, current["total_tokens"])
        current = _empty_usage()
    elif has_usage_record:
        # Chat turns since then are only in the flat totals. If the agent saved this run
        # at the full rate, the discount stays in the cost: better than to lose a chat.
        saved = _flat_totals(session_id, project_path)
        other_tokens = saved["total_tokens"] - current["total_tokens"] - effective_agent_saves * run_total
        if other_tokens > 0:
            current["total_tokens"] += other_tokens
            current["cost"] += max(0.0, saved["cost"] - current["cost"] - effective_agent_saves * delta_cost)

    updated = {
        "input_tokens": current["input_tokens"] + delta_in,
        "output_tokens": current["output_tokens"] + delta_out,
        "cached_tokens": current["cached_tokens"] + delta_cached,
        "total_tokens": current["total_tokens"] + run_total,
        "cost": round(current["cost"] + delta_cost, 6),
        "requests": current["requests"] + delta_requests,
    }

    if persist:
        try:
            # Write back to the same store the session lives in (project-scoped or
            # the global fallback) so cumulative totals don't split after a resume
            # of a globally-stored session (Issue #2421).
            store = _resolve_usage_store(session_id, project_path) or get_project_session_store(project_path)
            store.update_session_metadata(
                session_id,
                usage=updated,
                total_tokens=updated["total_tokens"],
                cost=updated["cost"],
            )
            # Avoid double-counting if accumulate is called again in-process.
            from praisonaiagents.telemetry.token_collector import get_token_collector

            get_token_collector().reset()
        except Exception:
            return current
    else:
        try:
            from praisonaiagents.telemetry.token_collector import get_token_collector

            get_token_collector().reset()
        except Exception:
            logger.debug("Failed to reset token collector after no-save run", exc_info=True)

    return updated


# ── Per-tool outcome tally (Issue #6158) ───────────────────────────────────
# Fed by the existing AFTER_TOOL hook payload (tool name, error, timing) and
# merged into the session's ``tool_stats`` metadata alongside token/cost, so
# ``praisonai usage --by tool`` has durable data to report. No core changes.
_tool_tally: Dict[str, Dict[str, Any]] = {}
_tool_tally_lock = threading.Lock()
_default_tool_hook_id: Optional[str] = None


def _empty_tool_stat() -> Dict[str, Any]:
    return {
        "calls": 0, "errors": 0, "total_ms": 0.0, "last_ms": 0.0,
        "last_error": None, "last_at": 0.0, "last_error_at": 0.0,
    }


def _on_after_tool(data: Any) -> None:
    """AFTER_TOOL hook: tally one tool outcome (never blocks or alters it)."""
    try:
        name = getattr(data, "tool_name", "") or "unknown"
        error = getattr(data, "tool_error", None)
        ms = float(getattr(data, "execution_time_ms", 0.0) or 0.0)
        now = time.time()
        with _tool_tally_lock:
            stat = _tool_tally.setdefault(name, _empty_tool_stat())
            stat["calls"] += 1
            stat["total_ms"] += ms
            stat["last_ms"] = ms
            stat["last_at"] = now
            if error:
                stat["errors"] += 1
                stat["last_error"] = str(error)[:500]
                stat["last_error_at"] = now
    except Exception:
        pass
    return None


def install_tool_stats_hook(registry: Any = None) -> None:
    """Register the per-tool tally on ``registry`` (default: global registry).

    Registration on the global registry is idempotent; a per-agent registry
    (which replaces the global one for that agent) gets its own registration.
    """
    global _default_tool_hook_id
    try:
        from praisonaiagents.hooks import HookEvent

        if registry is not None:
            registry.register_function(
                event=HookEvent.AFTER_TOOL, func=_on_after_tool, name="tool_stats"
            )
            return
        if _default_tool_hook_id is None:
            from praisonaiagents.hooks import add_hook

            _default_tool_hook_id = add_hook(HookEvent.AFTER_TOOL, _on_after_tool)
    except Exception:
        pass


def reset_tool_stats() -> None:
    """Clear the in-process tally (call at the start of a run)."""
    with _tool_tally_lock:
        _tool_tally.clear()


def merge_tool_stats(
    base: Optional[Dict[str, Any]], delta: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Merge per-tool ``delta`` counters into ``base`` (returns a new dict)."""
    merged: Dict[str, Dict[str, Any]] = {}
    for name, stat in (base or {}).items():
        if isinstance(stat, dict):
            merged[name] = {**_empty_tool_stat(), **stat}
    for name, stat in (delta or {}).items():
        if not isinstance(stat, dict):
            continue
        cur = merged.setdefault(name, _empty_tool_stat())
        cur["calls"] = int(cur.get("calls") or 0) + int(stat.get("calls") or 0)
        cur["errors"] = int(cur.get("errors") or 0) + int(stat.get("errors") or 0)
        cur["total_ms"] = round(
            float(cur.get("total_ms") or 0.0) + float(stat.get("total_ms") or 0.0), 3
        )
        # Keep whichever side ran most recently (timestamps, not merge order).
        if stat.get("calls") and float(stat.get("last_at") or 0.0) >= float(cur.get("last_at") or 0.0):
            cur["last_ms"] = round(float(stat.get("last_ms") or 0.0), 3)
            cur["last_at"] = float(stat.get("last_at") or 0.0)
        if stat.get("last_error") and float(stat.get("last_error_at") or 0.0) >= float(
            cur.get("last_error_at") or 0.0
        ):
            cur["last_error"] = stat["last_error"]
            cur["last_error_at"] = float(stat.get("last_error_at") or 0.0)
    return merged


def _flush_tool_stats(session_id: str, project_path: Optional[str] = None) -> None:
    """Merge (and drain) this run's tool tally into the session record.

    The merge runs inside the store's locked read-modify-write when available
    so concurrent CLI processes don't overwrite each other's counts, and the
    drained tally is restored if the write fails so a later flush retries it.
    """
    with _tool_tally_lock:
        if not _tool_tally:
            return
        delta = {k: dict(v) for k, v in _tool_tally.items()}
        _tool_tally.clear()
    ok = False
    try:
        store = _resolve_usage_store(session_id, project_path) or get_project_session_store(project_path)
        modify = getattr(store, "_modify_session_locked", None)
        if callable(modify):
            def _apply(session: Any) -> None:
                session.metadata["tool_stats"] = merge_tool_stats(
                    session.metadata.get("tool_stats"), delta
                )

            ok = bool(modify(session_id, _apply, error_label="merge tool stats"))
        else:
            try:
                existing = (getattr(store.get_session(session_id), "metadata", {}) or {}).get("tool_stats")
            except Exception:
                existing = None
            ok = bool(store.update_session_metadata(
                session_id, tool_stats=merge_tool_stats(existing, delta)
            ))
    except Exception:
        ok = False
    if not ok:
        with _tool_tally_lock:
            restored = merge_tool_stats(delta, _tool_tally)
            _tool_tally.clear()
            _tool_tally.update(restored)


def _first_exchange(history: List[Dict[str, Any]]) -> tuple:
    """Return ``(user_msg, assistant_msg)`` for the first user↔assistant turn.

    Returns ``(None, None)`` when the pair is not yet present or the contents
    are not plain non-empty strings.
    """
    user_msg = None
    assistant_msg = None
    for msg in history or []:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user" and not user_msg:
            if isinstance(content, str) and content.strip():
                user_msg = content
        elif role == "assistant" and not assistant_msg and user_msg:
            if isinstance(content, str) and content.strip():
                assistant_msg = content
                break
    return user_msg, assistant_msg


def maybe_auto_title_session(
    session_id: str,
    project_path: Optional[str] = None,
    explicit_title: bool = False,
    *,
    background: bool = False,
) -> Optional[str]:
    """Auto-generate a human-readable title after the first CLI exchange.

    Composes the already-shipped ``generate_title_async`` helper so
    ``session list`` / resume pickers show meaningful names instead of opaque
    ids (Issue #5141). No-op when a title already exists, when ``--title`` was
    given (``explicit_title``), or before the first user↔assistant pair lands.

    Best-effort: any failure degrades silently to the existing id/agent-name
    fallback and never errors the run. Returns the generated title when one was
    set, else ``None``.

    ``background=True`` leaves the model request to a detached process, so a
    one-shot command can exit right after its answer; it returns ``None``.
    Until the title lands, listings show their usual untitled fallback.
    """
    if not session_id or explicit_title:
        return None

    store = _resolve_usage_store(session_id, project_path) or get_project_session_store(project_path)
    if store is None:
        return None

    try:
        data = store.get_session(session_id)
        metadata = dict(getattr(data, "metadata", {}) or {})
    except Exception:
        return None

    existing = metadata.get("title")
    if isinstance(existing, str) and existing.strip():
        return None

    try:
        history = store.get_chat_history(session_id) or []
    except Exception:
        return None

    user_msg, assistant_msg = _first_exchange(history)
    if not user_msg or not assistant_msg:
        return None

    model = metadata.get("model")
    primary_model = model if isinstance(model, str) and model else None

    if background and _title_in_background(store, session_id, primary_model):
        return None
    return _generate_and_save_title(
        store, session_id, user_msg, assistant_msg, primary_model
    )


def _title_in_background(store, session_id: str, primary_model: Optional[str]) -> bool:
    """Title the session from a detached process; False when none was started.

    The run's working directory can be a temporary worktree that is removed on
    exit. So whatever depends on it, the store and the model from the project's
    configuration, is resolved here and the process runs in the session folder.
    """
    from ..utils.detached import spawn_detached_python

    try:
        session_dir = os.path.abspath(store.session_dir)
        from praisonaiagents.session.title import resolve_title_model

        llm_model = resolve_title_model(None, primary_model)
    except Exception:
        return False
    return spawn_detached_python(
        "from praisonai_code.cli.state.project_sessions import "
        "_title_saved_session as title; title(*sys.argv[1:])",
        session_dir,
        session_id,
        llm_model,
        cwd=session_dir,
    )


def _title_saved_session(session_dir: str, session_id: str, llm_model: str) -> None:
    """Entry point of the background process."""
    from praisonaiagents.session.store import DefaultSessionStore

    if not os.path.isdir(session_dir):
        return  # removed meanwhile; opening the store would create it again
    store = DefaultSessionStore(session_dir=session_dir)
    user_msg, assistant_msg = _first_exchange(store.get_chat_history(session_id))
    if user_msg and assistant_msg:
        _generate_and_save_title(
            store, session_id, user_msg, assistant_msg, llm_model=llm_model or None
        )


def _save_generated_title(store, session_id: str, title: str) -> bool:
    """Save ``title`` unless the session was named or deleted meanwhile.

    A manual ``rename_session`` or a delete from another process may land while
    the model request is in flight, so the check and the write share one lock.
    """
    def _is_named(metadata) -> bool:
        current = (metadata or {}).get("title")
        return isinstance(current, str) and bool(current.strip())

    if not store.session_exists(session_id):
        return False
    modify = getattr(store, "_modify_session_locked", None)
    if callable(modify):
        def _apply(session):
            # A session deleted just now loads as an empty one.
            if not session.messages or _is_named(session.metadata):
                return False
            session.metadata["title"] = title

        # Naming a session is not using it: keep its place in ``--continue``
        # order, and leave trimming its history to the store that owns it.
        try:
            return bool(modify(
                session_id, _apply, error_label="save generated title",
                apply_retention=False, touch=False,
            ))
        except TypeError:
            pass  # a store from an older praisonaiagents, without these options

    if _is_named(getattr(store.get_session(session_id), "metadata", None)):
        return False
    return bool(store.rename_session(session_id, title))


def _generate_and_save_title(
    store, session_id: str, user_msg: str, assistant_msg: str,
    primary_model: Optional[str] = None, llm_model: Optional[str] = None,
) -> Optional[str]:
    """Ask the model for a title and save it unless one landed meanwhile."""
    try:
        from praisonaiagents.session.title import generate_title_async

        async def _run() -> str:
            return await generate_title_async(
                user_msg, assistant_msg, llm_model=llm_model, primary_model=primary_model
            )

        try:
            import asyncio

            asyncio.get_running_loop()
        except RuntimeError:
            import asyncio

            title = asyncio.run(_run())
        else:
            # Running inside an event loop (e.g. TUI): run the coroutine in a
            # dedicated worker loop so we never block or reuse the caller's.
            import asyncio
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                title = pool.submit(asyncio.run, _run()).result()

        if title and title.strip():
            title = title.strip()
            return title if _save_generated_title(store, session_id, title) else None
    except Exception:
        return None

    return None