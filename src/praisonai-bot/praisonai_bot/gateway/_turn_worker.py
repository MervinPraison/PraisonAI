"""Run one gateway turn and exit. Started by ``SubprocessTurnExecutor``.

Reads one JSON document from stdin and writes one to stdout: ``{"ok": true,
"result": ...}`` or ``{"ok": false, "error": ...}``.
"""

import asyncio
import json
import logging
import os
import sys
from typing import Any, Dict, Optional

logger = logging.getLogger("praisonai_bot.gateway._turn_worker")  # not "__main__"


def _limit_memory(memory_mb: Optional[int]) -> None:
    if not memory_mb:
        return
    try:
        import resource

        size = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (size, size))
    except (ImportError, OSError, ValueError) as exc:
        logger.warning("gateway.executor.limits.memory_mb cannot be applied here: %s", exc)


def _apply_policy(request: Dict[str, Any]) -> None:
    """Apply the user's permission rules, and deny what needs an approval."""
    from praisonaiagents.approval import get_approval_registry
    from praisonaiagents.approval.backends import CallbackBackend
    from praisonaiagents.approval.protocols import ApprovalDecision
    from praisonaiagents.permissions.user_rules import set_user_permissions

    set_user_permissions(request.get("permissions"))
    # It would answer before the backend. Set and not removed: a .env file that
    # is loaded later fills in only what is missing.
    os.environ["PRAISONAI_AUTO_APPROVE"] = "false"
    get_approval_registry().set_backend(CallbackBackend(lambda *_: ApprovalDecision(
        approved=False, reason="Nobody can approve a tool in an isolated gateway turn",
    )))


def _build_gateway(request: Dict[str, Any]) -> Any:
    from praisonaiagents.gateway import GatewayConfig, SessionConfig

    from .server import WebSocketGateway

    # Without a token, the gateway would save a new one to the user's .env. It
    # exports the token, so a tool that calls the running gateway needs the real one.
    gateway = WebSocketGateway(config=GatewayConfig(
        auth_token=os.environ.get("GATEWAY_AUTH_TOKEN") or "turn-worker",
        session_config=SessionConfig(persist=False),
    ))
    gateway._apply_outbound_hooks_from_config(
        {"gateway": {"hooks_outbound": request.get("hooks_outbound")}}
    )
    gateway._create_agents_from_config(
        {request["agent_id"]: request["agent"]},
        default_model=request.get("default_model"),
        guardrails_cfg=request.get("guardrails"),
        durable_runs=request.get("durable_runs", False),
        mcp_servers_cfg=request.get("mcp_servers"),
    )
    return gateway


async def _run(request: Dict[str, Any], result_fd: int) -> None:
    from ..bots._turn_outcome import in_session

    gateway = agent = None
    spent = request.get("spent", 0.0)
    try:
        _apply_policy(request)
        gateway = _build_gateway(request)
        agent = gateway.get_agent(request["agent_id"])
        agent.chat_history = request["history"]
        agent._total_cost = spent  # ``max_budget`` covers all turns, not one
        with in_session(request.get("session_id")):
            result = await gateway._dispatch_agent_turn(
                agent, request["content"], attachments=request.get("attachments"),
            )
        reply = {"ok": True, "result": result}
    except Exception as exc:
        from .server import _turn_error_payload

        # Only here is the exception itself, with its type and the provider's headers.
        reply = {
            "ok": False, "error": str(exc) or type(exc).__name__, "details": _turn_error_payload(exc),
        }
    if agent is not None:
        reply["cost"] = agent._total_cost - spent
    # Closing it completes the answer, so a clean-up that hangs cannot lose it.
    with os.fdopen(result_fd, "w") as result_file:
        result_file.write(json.dumps(reply, default=str, skipkeys=True))
    if gateway is not None:
        gateway._prune_mcp_pool(None)


def main() -> None:
    # Descriptor 1 becomes stderr, so what a tool prints cannot damage the result.
    result_fd = os.dup(1)
    os.dup2(2, 1)
    request = json.load(sys.stdin)
    _limit_memory(request["limits"].get("memory_mb"))
    asyncio.run(_run(request, result_fd))


if __name__ == "__main__":
    main()
