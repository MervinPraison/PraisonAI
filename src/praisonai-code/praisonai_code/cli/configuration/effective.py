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


def _agent_model(agent: str) -> Optional[str]:
    """Return a named custom agent's frontmatter model, as run's preview does."""
    try:
        from praisonai_code.cli.features.custom_definitions import load_agent_from_name

        llm = (load_agent_from_name(agent) or {}).get("llm")
    except Exception:
        return None
    if isinstance(llm, dict):
        llm = llm.get("model")
    return (llm.strip() or None) if isinstance(llm, str) else None


def _resolve_model(
    model: Optional[str],
    config: Any,
    session_id: Optional[str],
    agent: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """Mirror run's model precedence: flag > config > session > agent > default."""
    if model:
        return {"value": model, "source": "flag:--model"}
    configured = getattr(getattr(config, "agent", None), "model", None)
    if configured:
        return {"value": configured, "source": "config:agent.model"}
    if session_id:
        try:
            from ..state.project_sessions import find_session_model

            recorded = find_session_model(session_id)
        except Exception:
            recorded = None
        if recorded:
            return {"value": recorded, "source": f"session:{session_id}"}
    if agent:
        agent_model = _agent_model(agent)
        if agent_model:
            return {"value": agent_model, "source": f"agent:{agent}"}
    from .model_resolver import explain_default_model

    value, source = explain_default_model()
    return {"value": value, "source": source}


def resolve_effective_config(
    target: Optional[str] = None,
    *,
    model: Optional[str] = None,
    tools: Optional[str] = None,
    toolset: Optional[str] = None,
    approval: Optional[str] = None,
    allow: Optional[List[str]] = None,
    deny: Optional[List[str]] = None,
    permissions: Optional[str] = None,
    permission_default: Optional[str] = None,
    continue_session: bool = False,
    session: Optional[str] = None,
    fork: bool = False,
    agent: Optional[str] = None,
) -> Dict[str, Any]:
    """Return the effective configuration a ``run`` with these options would use.

    The result is a plain JSON-serialisable dict with ``target``, ``model``
    (value + source), ``tools``, ``permissions`` (mode + merged rules),
    ``mcp_servers``, ``session``, ``config_sources`` and ``paths``.
    """
    from .paths import get_sessions_dir, get_state_dir, get_user_config_dir
    from .resolver import resolve_config
    from ..commands.run import (
        _collect_mcp_servers_from_config,
        _is_yaml_file,
        _parse_permissions,
        _permissions_from_config,
    )

    try:
        config = resolve_config()
    except (ValueError, OSError):
        config = None

    # Session plan (same semantics as run: --session wins, --continue = latest).
    session_id = session
    if continue_session and not session_id:
        try:
            from ..state.project_sessions import find_last_session

            session_id = find_last_session()
        except Exception:
            session_id = None
    if session and fork:
        session_mode = "fork"
    elif session_id:
        session_mode = "continue"
    else:
        session_mode = "new"

    # Permission rules: config underneath, CLI flags on top (as in run).
    rules = dict(_permissions_from_config(config) or {}) if config else {}
    rules.update(_parse_permissions(allow, deny, permissions, permission_default) or {})

    if agent:
        kind = "agent"
    elif target and _is_yaml_file(target):
        kind = "yaml"
    elif target:
        kind = "prompt"
    else:
        kind = "none"

    return {
        "target": {"kind": kind, "value": agent or target},
        "model": _resolve_model(model, config, session_id, agent),
        "tools": _requested_tools(tools, toolset),
        "permissions": {"mode": approval or "default", "rules": rules},
        "mcp_servers": [
            s.get("name") for s in (_collect_mcp_servers_from_config(config) if config else [])
        ],
        "session": {"mode": session_mode, "id": session_id},
        "config_sources": list(getattr(config, "sources", None) or []),
        "paths": {
            "home": str(get_user_config_dir()),
            "state": str(get_state_dir()),
            "sessions": str(get_sessions_dir()),
            "cwd": os.getcwd(),
        },
    }
