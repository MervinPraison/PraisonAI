"""In-session project rules reload for interactive CLI (#7954)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple

DEFAULT_BASE_INSTRUCTIONS = (
    "You are Praison AI, a helpful assistant. Be concise and helpful. "
    "You have access to tools for file operations, code execution, and web search."
)

RULES_RELOAD_NOTICE = "↻ rules reloaded"


@dataclass
class InteractiveRulesSession:
    """Shared ``RulesManager`` + instruction baseline for a warm agent."""

    manager: Any
    base_instructions: str
    max_chars: int
    auto_reload: bool


def resolve_rules_policy(
    *,
    no_rules: bool,
    no_save: bool = False,
) -> Tuple[bool, bool, int]:
    """Return ``(should_load_rules, auto_reload, max_chars)``."""
    should_load = not no_rules
    auto_reload = True
    max_chars = 32000
    try:
        from praisonai_code.cli.configuration.loader import load_config

        cfg = load_config()
        should_load = should_load and cfg.rules.auto
        max_chars = cfg.rules.max_chars
        auto_reload = getattr(cfg.rules, "auto_reload", True)
    except Exception:
        pass
    if no_save:
        auto_reload = False
    return should_load, auto_reload, max_chars


def compose_instructions(base: str, rules_context: Optional[str]) -> str:
    if rules_context:
        return f"{rules_context}\n\n{base}"
    return base


def create_rules_session(
    *,
    workspace: Optional[str],
    no_rules: bool,
    no_save: bool = False,
    base_instructions: str = DEFAULT_BASE_INSTRUCTIONS,
) -> Optional[InteractiveRulesSession]:
    should_load, auto_reload, max_chars = resolve_rules_policy(
        no_rules=no_rules, no_save=no_save
    )
    if not should_load:
        return None
    try:
        from praisonaiagents.memory import RulesManager
    except ImportError:
        return None
    manager = RulesManager(workspace_path=workspace or os.getcwd(), verbose=0)
    return InteractiveRulesSession(
        manager=manager,
        base_instructions=base_instructions,
        max_chars=max_chars,
        auto_reload=auto_reload,
    )


def build_instructions(session: InteractiveRulesSession) -> str:
    context = session.manager.build_rules_context(max_chars=session.max_chars)
    return compose_instructions(session.base_instructions, context or None)


def apply_rules_to_agent(agent: Any, session: InteractiveRulesSession) -> None:
    agent.instructions = build_instructions(session)


def refresh_rules_on_agent(
    session: InteractiveRulesSession,
    agent: Any,
    *,
    force: bool = False,
) -> Optional[str]:
    """Reload when stale (or *force*) and patch the agent's instructions."""
    if not force and not session.auto_reload:
        return None
    if force:
        session.manager.reload(force=True)
    elif session.manager.is_stale():
        if not session.manager.reload():
            return None
    else:
        return None
    apply_rules_to_agent(agent, session)
    return RULES_RELOAD_NOTICE