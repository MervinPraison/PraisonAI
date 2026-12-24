"""
praisonai.security — Agent security utilities for PraisonAI.

Provides:
- Prompt injection defense (6-check pipeline)
- Append-only audit log for tool calls
- Protected paths guard for code tools

All features are opt-in with zero overhead when not enabled.

Usage (simplest):
    from praisonai.security import enable_security
    enable_security()

    from praisonaiagents import Agent
    agent = Agent(instructions="You are a researcher")
    agent.start("Research the latest AI news")

Usage (selective):
    from praisonai.security import enable_injection_defense, enable_audit_log
    enable_injection_defense()
    enable_audit_log()
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Union

if TYPE_CHECKING:
    from .injection import InjectionDefense, ScanResult, ThreatLevel
    from .audit import AuditLogHook
    from .protected import is_protected, get_protection_reason, PROTECTED_PATHS
    from praisonaiagents.hooks import HookRegistry

_THRESHOLD_NAMES = ("low", "medium", "high", "critical")


@dataclass
class SecurityConfig:
    """Scoped security policy for wrapper hosts such as ``AgentOS``.

    Applied to a private :class:`~praisonaiagents.hooks.HookRegistry` per host
    instance rather than the process-global registry, so independent hosts or
    tenants cannot leak ``extra_patterns`` or audit sinks into one another.
    Hosts that leave ``audit_log_path`` unset share ``~/.praisonai/audit.jsonl``,
    whose entries do not name the host; give each its own path to keep them apart.

    ``block_threshold`` is the lowest finding level that blocks. A match of an
    ``extra_patterns`` entry alone is a "medium" finding, so the default "high"
    does not block it. No finding is rated "low", so "low" acts like "medium".
    """

    injection_defense: bool = False
    block_threshold: Union[int, str] = "high"
    extra_patterns: List[str] = field(default_factory=list)
    audit_enabled: bool = False
    audit_log_path: Optional[str] = None
    include_output_in_audit: bool = False

    def __post_init__(self) -> None:
        self._resolved_threshold()

    def _resolved_threshold(self) -> int:
        val = self.block_threshold
        if isinstance(val, str) and val.strip().lower() in _THRESHOLD_NAMES:
            return _THRESHOLD_NAMES.index(val.strip().lower())
        if isinstance(val, int) and not isinstance(val, bool) and 0 <= val <= 3:
            return int(val)
        raise ValueError(
            f"Invalid block_threshold {val!r}; expected one of "
            f"{list(_THRESHOLD_NAMES)} or an int in 0..3."
        )

    @property
    def enabled(self) -> bool:
        return bool(self.injection_defense or self.audit_enabled)


def resolve_security_config(
    security: Union[bool, SecurityConfig, Dict[str, Any], None],
) -> Optional[SecurityConfig]:
    """Normalize ``bool | SecurityConfig | dict | None`` into a ``SecurityConfig``."""
    if security is None or security is False:
        return None
    if security is True:
        return SecurityConfig(injection_defense=True, audit_enabled=True)
    if isinstance(security, SecurityConfig):
        return security if security.enabled else None
    if isinstance(security, dict):
        cfg = SecurityConfig(**security)
        return cfg if cfg.enabled else None
    raise TypeError(
        "security must be a bool, SecurityConfig, dict, or None; "
        f"got {type(security).__name__}"
    )


__all__ = [
    # Classes
    "SecurityConfig",
    "InjectionDefense",
    "AuditLogHook",
    # Functions — injection
    "scan_text",
    "detect_instruction_patterns",
    "detect_authority_claims",
    "detect_boundary_manipulation",
    "detect_obfuscation",
    "detect_financial_manipulation",
    "detect_self_harm_instructions",
    # Functions — protected paths
    "is_protected",
    "get_protection_reason",
    "PROTECTED_PATHS",
    # One-line enable helpers
    "enable_injection_defense",
    "enable_audit_log",
    "enable_security",
]


def __getattr__(name: str):
    """Lazy load all security components."""
    _injection_exports = {
        "InjectionDefense", "ScanResult", "ThreatLevel",
        "scan_text",
        "detect_instruction_patterns",
        "detect_authority_claims",
        "detect_boundary_manipulation",
        "detect_obfuscation",
        "detect_financial_manipulation",
        "detect_self_harm_instructions",
    }
    _audit_exports = {"AuditLogHook"}
    _protected_exports = {"is_protected", "get_protection_reason", "resolve_real_path", "PROTECTED_PATHS", "PROTECTED_PATTERNS"}

    if name in _injection_exports:
        from . import injection as _inj
        return getattr(_inj, name)
    if name in _audit_exports:
        from . import audit as _aud
        return getattr(_aud, name)
    if name in _protected_exports:
        from . import protected as _prot
        return getattr(_prot, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ─── One-line enable helpers ──────────────────────────────────────────────────

def _register_hook(registry, event: str, func) -> str:
    """Register ``func`` on ``registry``, or on the process-global one when None."""
    if registry is None:
        from praisonaiagents.hooks import add_hook
        return add_hook(event, func)
    from praisonaiagents.hooks import HookEvent
    return registry.register_function(HookEvent(event), func)


def enable_injection_defense(
    extra_patterns: Optional[List[str]] = None,
    block_threshold: Optional[int] = None,
    trusted_sources: Optional[List[str]] = None,
    *,
    registry: Optional["HookRegistry"] = None,
) -> Dict[str, str]:
    """
    Enable prompt injection defense on the selected hook registry.

    Registers hooks on BEFORE_TOOL and BEFORE_AGENT events that scan
    inputs through a 6-check pipeline and block critical threats.

    .. warning::
        By default this registers on the **process-global**
        ``praisonaiagents.hooks`` registry. In a
        multi-tenant host (e.g. ``praisonai serve``) do not rely on this for
        per-tenant isolation; pass ``registry=`` instead (see below).
        Remove returned hook IDs with ``registry.unregister(id)`` when
        scoped, or ``praisonaiagents.hooks.remove_hook(id)`` when global.

    Args:
        extra_patterns: Additional regex patterns to detect (appended to defaults).
        block_threshold: Override the threat level that triggers blocking.
                         3 = CRITICAL, 2 = HIGH (default), 1 = MEDIUM.
        trusted_sources: Source names that bypass blocking (in addition to defaults).
        registry: Optional per-agent ``HookRegistry``. When given, the hooks are
                  registered there instead of the process-global registry, so
                  they apply only to agents built with
                  ``Agent(hooks=HooksConfig(registry=registry))``.

    Returns:
        Dictionary with hook IDs: {"before_tool": str, "before_agent": str}

    Example:
        >>> from praisonai.security import enable_injection_defense
        >>> enable_injection_defense()
    """
    from .injection import InjectionDefense, ThreatLevel

    # HIGH matches InjectionDefense()'s class default and scan_text()'s own
    # blocking policy. It blocks any single dangerous-category hit (instruction
    # override, financial manipulation, self-harm) or any two categories total,
    # so the documented one-liner is genuinely "safe by default" rather than
    # requiring 3+ distinct vectors that CRITICAL demanded.
    threshold = ThreatLevel(block_threshold) if block_threshold is not None else ThreatLevel.HIGH

    defense = InjectionDefense(
        extra_patterns=extra_patterns,
        block_threshold=threshold,
        trusted_sources=trusted_sources,
    )

    # Register both before_tool and before_agent hooks
    tool_hook_id = _register_hook(registry, "before_tool", defense.create_hook())
    agent_hook_id = _register_hook(registry, "before_agent", defense.create_agent_hook())

    return {"before_tool": tool_hook_id, "before_agent": agent_hook_id}


def enable_audit_log(
    log_path: Optional[str] = None,
    include_output: bool = False,
    *,
    registry: Optional["HookRegistry"] = None,
) -> str:
    """
    Enable an append-only JSONL audit log on the selected hook registry.

    .. warning::
        By default this registers on the **process-global**
        ``praisonaiagents.hooks`` registry; the audit sink applies to every
        Agent in the process. Pass ``registry=`` to scope it to specific agents.
        Remove the returned hook ID with ``registry.unregister(id)`` when
        scoped, or ``praisonaiagents.hooks.remove_hook(id)`` when global.

    Args:
        log_path: Path to the audit log file.
                  Defaults to ~/.praisonai/audit.jsonl.
        include_output: Whether to include tool output in log entries.
        registry: Optional per-agent ``HookRegistry`` to register on instead of
                  the process-global registry.

    Returns:
        Hook ID string.

    Example:
        >>> from praisonai.security import enable_audit_log
        >>> enable_audit_log()
    """
    from .audit import AuditLogHook

    audit = AuditLogHook(log_path=log_path, include_output=include_output)
    return _register_hook(registry, "after_tool", audit.create_after_tool_hook())


def enable_security(
    log_path: Optional[str] = None,
    include_output: bool = False,
    extra_patterns: Optional[List[str]] = None,
    *,
    registry: Optional["HookRegistry"] = None,
) -> dict:
    """
    Enable all security features in one call.

    Activates both injection defense and audit logging globally, or only for
    agents that use ``registry`` when it is given.

    .. warning::
        Without ``registry=`` these hooks register on the **process-global**
        ``praisonaiagents.hooks`` registry and apply to every Agent in the
        process; in a multi-tenant host (e.g. ``praisonai serve``) one tenant's
        ``extra_patterns`` would apply to all tenants. For per-tenant policy,
        build a ``HookRegistry`` per tenant, pass it here and to
        ``Agent(hooks=HooksConfig(registry=...))``. That Agent uses the
        supplied registry in place of the process-global registry.

    Args:
        log_path: Audit log path (default: ~/.praisonai/audit.jsonl).
        include_output: Include tool output in audit entries.
        extra_patterns: Extra injection detection patterns.
        registry: Optional per-agent ``HookRegistry`` to register on instead of
                  the process-global registry.

    Returns:
        The "injection" entry maps event names to hook IDs. The "audit"
        entry is a single hook ID. Remove each ID with
        ``registry.unregister(id)`` when scoped, or
        ``praisonaiagents.hooks.remove_hook(id)`` when global.

    Example:
        >>> from praisonai.security import enable_security
        >>> enable_security()

        Then use Agent normally — no extra parameters needed:
        >>> from praisonaiagents import Agent
        >>> agent = Agent(instructions="You are a researcher")
        >>> agent.start("Research AI news")

        Per-tenant (scoped) policy:
        >>> from praisonaiagents import Agent, HooksConfig
        >>> from praisonaiagents.hooks import HookRegistry
        >>> tenant_hooks = HookRegistry()
        >>> enable_security(extra_patterns=[r"wire funds"], registry=tenant_hooks)
        >>> agent = Agent(instructions="...", hooks=HooksConfig(registry=tenant_hooks))
    """
    injection_id = enable_injection_defense(
        extra_patterns=extra_patterns, registry=registry
    )
    audit_id = enable_audit_log(
        log_path=log_path, include_output=include_output, registry=registry
    )
    return {"injection": injection_id, "audit": audit_id}
