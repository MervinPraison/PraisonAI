"""
Read-only report of what a ``praisonai run`` invocation resolves to.

Backs ``praisonai run --dry-run`` / ``--explain`` and is callable from Python.
It reuses the existing resolvers (layered config, ``explain_default_model``,
the run command's permission and MCP helpers) and never builds an Agent,
connects to MCP servers, imports tools, persists state or calls an LLM.
"""

import os
from typing import Any, Dict, List, Optional


def _requested_tools(tools: Optional[str], toolset: Optional[str]) -> List[Dict[str, str]]:
    """List requested tools by name without importing or instantiating them."""
    requested: List[Dict[str, str]] = []
    for item in (v.strip() for v in (tools or "").split(",")):
        if not item:
            continue
        kind = "file" if item.endswith(".py") or os.path.exists(item) else "name"
        requested.append({"name": item, "kind": kind, "origin": "--tools"})
    for item in (v.strip() for v in (toolset or "").split(",")):
        if item:
            requested.append({"name": item, "kind": "toolset", "origin": "--toolset"})
    return requested


def _resolve_model(model: Optional[str], config: Any) -> Dict[str, Optional[str]]:
    if model:
        return {"value": model, "source": "flag:--model"}
    configured = getattr(getattr(config, "agent", None), "model", None)
    if configured:
        return {"value": configured, "source": "config:agent.model"}
    from .model_resolver import explain_default_model

    value, source = explain_default_model(use_recent=False)
    return {"value": value, "source": source}


def resolve_effective_config(
    target: str,
    *,
    model: Optional[str] = None,
    tools: Optional[str] = None,
    toolset: Optional[str] = None,
    approval: Optional[str] = None,
    allow: Optional[List[str]] = None,
    deny: Optional[List[str]] = None,
    permissions: Optional[str] = None,
    permission_default: Optional[str] = None,
    mcp: Optional[str] = None,
) -> Dict[str, Any]:
    """Return the effective configuration a ``run`` with these options would use.

    The result is a plain JSON-serialisable dict with ``target``, ``model``
    (value + source), ``tools``, ``permissions`` (mode + merged rules),
    ``mcp_servers``, ``session``, ``config_sources`` and ``paths``.
    """
    from .paths import get_sessions_dir, get_state_dir, get_user_config_dir
    from .resolver import resolve_config
    from ..commands.run import _is_yaml_file, _parse_permissions, _resolve_run_defaults

    if not target or _is_yaml_file(target):
        raise ValueError("Preview requires a direct prompt")
    config = resolve_config()
    explicit = _parse_permissions(allow, deny, permissions, permission_default)
    rules, servers = _resolve_run_defaults(config, explicit)
    return {
        "target": {"kind": "prompt", "value": target},
        "model": _resolve_model(model, config),
        "tools": _requested_tools(tools, toolset),
        "permissions": {"mode": approval or "default", "rules": rules or {}},
        "mcp_servers": [server.get("name") for server in servers] + (["--mcp"] if mcp else []),
        "session": {"mode": "new", "id": None},
        "config_sources": list(getattr(config, "sources", None) or []),
        "paths": {
            "home": str(get_user_config_dir()),
            "state": str(get_state_dir()),
            "sessions": str(get_sessions_dir()),
            "cwd": os.getcwd(),
        },
    }
