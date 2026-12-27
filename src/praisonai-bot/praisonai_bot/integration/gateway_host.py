"""Pattern C — integrated AIUIGateway launcher."""

from __future__ import annotations

import asyncio
from typing import Any, Optional


async def _run_integrated_gateway_async(
    *,
    port: int = 8765,
    host: str = "127.0.0.1",
    static_dir: Optional[str] = None,
    ui_config: Optional[dict[str, Any]] = None,
    **configure_kwargs: Any,
) -> None:
    """Start ``AIUIGateway`` after ``configure_host()`` (Pattern B/C parity)."""
    from praisonai_bot.integration.host_app import configure_host
    from praisonaiui.integration import AIUIGateway

    configure_host(**configure_kwargs)
    gateway = AIUIGateway(
        host=host,
        port=port,
        static_dir=static_dir,
        ui_config=ui_config or {},
    )
    # start() sets a new provider that knows only the agents of the gateway, so
    # the agents of configure_host() must be registered here too.
    agents = configure_kwargs.get("agents") or []
    names = [getattr(agent, "name", None) or getattr(agent, "agent_id", None) or "agent" for agent in agents]
    reserved = set(names)
    registered = set()
    for agent, name in zip(agents, names):
        agent_id = name
        if agent_id in registered:
            # Keep the first use of each existing name and reserve names that appear later.
            suffix = 2
            while f"{name}-{suffix}" in reserved or f"{name}-{suffix}" in registered:
                suffix += 1
            agent_id = f"{name}-{suffix}"
        gateway.register_agent(agent, agent_id=agent_id)
        registered.add(agent_id)
    await gateway.start()


def run_integrated_gateway(
    *,
    port: int = 8765,
    host: str = "127.0.0.1",
    static_dir: Optional[str] = None,
    ui_config: Optional[dict[str, Any]] = None,
    **configure_kwargs: Any,
) -> None:
    """Sync wrapper for integrated gateway (for CLI usage)."""
    asyncio.run(_run_integrated_gateway_async(
        port=port,
        host=host,
        static_dir=static_dir,
        ui_config=ui_config,
        **configure_kwargs
    ))


# Alias for backward compatibility
async def run_integrated_gateway_async(**kwargs) -> None:
    """Async version (for direct usage)."""
    await _run_integrated_gateway_async(**kwargs)
