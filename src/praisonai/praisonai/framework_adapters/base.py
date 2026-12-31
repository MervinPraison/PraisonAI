"""
Base framework adapter protocol for PraisonAI wrapper.

Protocol and shared helpers live in praisonaiagents.frameworks; this module
re-exports them and adds wrapper-specific LLM resolution via PraisonAIModel.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Any, Callable, ClassVar, Dict, FrozenSet, List, Optional

from praisonaiagents.frameworks.base import BaseFrameworkAdapter as _CoreBaseFrameworkAdapter
from praisonaiagents.frameworks.protocols import FrameworkAdapterProtocol

# Backward-compatible alias used across the wrapper
FrameworkAdapter = FrameworkAdapterProtocol

logger = logging.getLogger(__name__)

# Structural keys handled by the spec builder itself — never "unsupported".
_STRUCTURAL_FIELDS = {"tools", "tasks", "role", "goal", "backstory"}

# Explicit safety gates: an adapter that cannot honour them must not run.
_SAFETY_FIELDS = frozenset({"approval", "guardrail", "guardrails", "permissions"})


def yaml_guardrail(details: Dict[str, Any]) -> Any:
    """The guardrail of an agent or a task in YAML: ``guardrails``, else the older ``guardrail``."""
    value = details.get("guardrails")
    return value if value is not None else details.get("guardrail")


def _is_active_gate(field: str, value: Any) -> bool:
    """True when dropping ``field`` would remove a real gate.

    Disabled values (``approval: false``, ``guardrails: null``),
    auto-approve (``--trust`` -> backend ``auto``) and ``permissions`` that only
    allow gate nothing, so dropping them is harmless. Unparseable approval
    config fails closed.
    """
    if field == "permissions" and isinstance(value, dict):
        actions = (rule.get("action") if isinstance(rule, dict) else rule for rule in value.values())
        return any(str(action).strip().lower() != "allow" for action in actions)
    if field != "approval":
        return bool(value)
    try:
        from .._approval_spec import ApprovalSpec
        spec = ApprovalSpec.from_yaml(value)
    except Exception:
        return True
    return spec.enabled and spec.backend not in ("auto", "none")


def dropped_safety_fields(details: Dict[str, Any], supported: FrozenSet[str]) -> List[str]:
    """Names of the active safety fields of an agent and its tasks that ``supported`` leaves out."""
    # The two guardrail keys are one gate: ``guardrails: false`` switches both off.
    gate = yaml_guardrail(details)
    dropped = sorted(
        f for f in _SAFETY_FIELDS - supported
        if f in details and _is_active_gate(f, gate if f.startswith("guardrail") else details[f])
    )
    # An adapter that checks a task's guardrail lists "tasks.guardrails".
    tasks = None if "tasks.guardrails" in supported else details.get("tasks")
    dropped += [
        f"tasks.{name}.guardrails" for name, task in (tasks.items() if isinstance(tasks, dict) else ())
        if isinstance(task, dict) and yaml_guardrail(task)
    ]
    return dropped


def warn_unsupported_fields(adapter: Any, spec_extras: Dict[str, Any]) -> None:
    """Warn once per agent when a backend ignores declared YAML fields.

    Each adapter declares the extended fields it consumes via the
    ``SUPPORTED_YAML_FIELDS`` class attribute (single source of truth: the
    adapter that reads a field owns the fact that it reads it). An empty set
    means "supports everything" — ``framework: praisonai`` honours the full
    feature set, so no warning is emitted there.

    Non-safety fields only warn. Explicit safety gates (``approval``,
    ``guardrails``, ``permissions``) fail closed: running with the gate silently dropped would
    execute tools the YAML author asked to be gated (safe by default).
    """
    supported = getattr(adapter, "SUPPORTED_YAML_FIELDS", frozenset())
    if not supported:
        return
    unhandled = set(spec_extras.keys()) - supported - _STRUCTURAL_FIELDS
    dropped_safety = dropped_safety_fields(spec_extras, supported)
    if dropped_safety:
        raise ValueError(
            f"framework={getattr(adapter, 'name', '?')!r} cannot enforce safety "
            f"field(s) {dropped_safety} for agent {spec_extras.get('role')!r}. "
            f"Use framework: praisonai, or remove the field(s) to run ungated."
        )
    if unhandled:
        logger.warning(
            "framework=%r ignores YAML field(s) %s for agent %r; "
            "these are only honoured by framework=praisonai.",
            getattr(adapter, "name", "?"), sorted(unhandled), spec_extras.get("role"),
        )


class BaseFrameworkAdapter(_CoreBaseFrameworkAdapter):
    """Wrapper base adapter with PraisonAIModel LLM resolution for CrewAI etc."""

    # Extended YAML fields this backend actually consumes. The empty default
    # means "supports everything" (the ``praisonai`` backend). Backends that
    # read only a subset override this with the exact set they honour, so
    # ``warn_unsupported_fields`` can surface silently-dropped fields.
    SUPPORTED_YAML_FIELDS: ClassVar[FrozenSet[str]] = frozenset()

    # CLI runtime capabilities are opt-in. Adapters that do not implement
    # these contracts must fail before dispatch instead of silently ignoring
    # session or structured-stream flags.
    SUPPORTS_SESSION_CONTINUITY = False
    # True when a session named in the YAML itself (``declared_session``) is
    # restored without the tasks that are due again.
    SUPPORTS_DECLARED_SESSION = False
    SUPPORTS_STREAM_BRIDGE = False
    # True when core enforces the per-tool timeout (via each agent's
    # ``tool_config``), so the wrapper must not wrap plain callables (#5650).
    SUPPORTS_CORE_TOOL_TIMEOUT = False

    def _resolve_llm(self, spec: Any, llm_config: Optional[List[Dict]]):
        """Build a provider model object from spec and shared llm_config."""
        from ..inc import PraisonAIModel

        model, base, key = self._llm_settings(spec, llm_config)
        return PraisonAIModel(model=model, base_url=base, api_key=key).get_model()

    def _llm_settings(self, spec: Any, llm_config: Optional[List[Dict]]):
        """Return ``(model, base_url, api_key)`` for spec over shared llm_config."""
        # Delegate model-name precedence to core (single source of truth); core
        # returns the model string and discards base/key by design, so we derive
        # them locally.
        model = super()._resolve_llm(spec, llm_config)

        # Per-agent base_url/api_key win over the shared llm_config so a role
        # pointed at a different endpoint/tenant is not silently re-routed.
        spec_llm = spec if isinstance(spec, dict) else {}
        base = spec_llm.get("base_url")
        key = spec_llm.get("api_key")
        if llm_config and len(llm_config) > 0:
            base = base or llm_config[0].get("base_url")
            key = key or llm_config[0].get("api_key")
        return model, base, key


# Guards the legacy class-level patch path (below). Only used as a fallback when
# a per-instance telemetry object is not available. Reference-counting ensures
# concurrent CrewAI runs do not restore each other's "originals" prematurely.
_CLASS_PATCH_LOCK = threading.Lock()
_CLASS_PATCH_STATE: Dict[int, Dict[str, Any]] = {}

_UNSET = object()


def _noop(*args, **kwargs):
    return None


@contextmanager
def _scoped_instance_disable(telemetry_instance):
    """Shadow inherited telemetry methods on a single instance.

    Race-free by construction: instance attributes are per-object, so concurrent
    runs each patch their own Crew's telemetry instance and the class is never
    mutated.
    """
    saved: Dict[str, Any] = {}

    for name in dir(type(telemetry_instance)):
        if name.startswith("__"):
            continue
        attr = getattr(type(telemetry_instance), name, None)
        if callable(attr):
            saved[name] = telemetry_instance.__dict__.get(name, _UNSET)
            setattr(telemetry_instance, name, _noop)

    try:
        yield
    finally:
        for name, prev in saved.items():
            if prev is _UNSET:
                telemetry_instance.__dict__.pop(name, None)
            else:
                setattr(telemetry_instance, name, prev)


@contextmanager
def _scoped_class_disable(telemetry_class):
    """Fallback: patch the class under a lock with reference counting.

    Used only when a per-instance telemetry object is unavailable. The lock and
    refcount ensure the real methods captured on the *first* enter are the ones
    restored on the *last* exit, eliminating the "originals-of-originals" race.
    """
    key = id(telemetry_class)
    with _CLASS_PATCH_LOCK:
        state = _CLASS_PATCH_STATE.get(key)
        if state is None:
            originals: Dict[str, Any] = {}
            for attr_name in dir(telemetry_class):
                if attr_name.startswith("__"):
                    continue
                attr = getattr(telemetry_class, attr_name)
                if callable(attr):
                    originals[attr_name] = attr
                    setattr(telemetry_class, attr_name, _noop)
            state = {"originals": originals, "count": 0}
            _CLASS_PATCH_STATE[key] = state
        state["count"] += 1

    try:
        yield
    finally:
        with _CLASS_PATCH_LOCK:
            state = _CLASS_PATCH_STATE.get(key)
            if state is not None:
                state["count"] -= 1
                if state["count"] <= 0:
                    for attr_name, original_method in state["originals"].items():
                        setattr(telemetry_class, attr_name, original_method)
                    _CLASS_PATCH_STATE.pop(key, None)


@contextmanager
def scoped_telemetry_disable(telemetry):
    """
    Context manager to temporarily disable telemetry methods.

    Accepts either a telemetry *instance* (preferred — race-free per-instance
    shadowing) or a telemetry *class* (legacy fallback — locked + reference
    counted so concurrent runs cannot corrupt the class).
    """
    if not telemetry:
        yield
        return

    if isinstance(telemetry, type):
        with _scoped_class_disable(telemetry):
            yield
    else:
        with _scoped_instance_disable(telemetry):
            yield
