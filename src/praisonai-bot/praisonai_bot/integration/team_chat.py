"""Browser team chat: run a gateway config's room in the dashboard chat.

``praisonai-bot claw --config team-chat.yaml`` loads the same file that
``praisonai-bot gateway start --config`` uses, builds its agents and its first
``rooms:`` entry, and shows each member's turn in the chat under that member's
name. No channel tokens are needed: the room runs on its own, without Telegram.
"""

from __future__ import annotations

import logging
import secrets
from typing import Any, Awaitable, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# ``(member, text) -> None``: shows one finished turn to the viewer.
TurnPoster = Callable[[str, str], Awaitable[None]]

# Pre-filled first request, so a new visitor can press Enter and watch.
SAMPLE_REQUEST = "Plan a weekend in Cambridge under £300"


def load_team(config_path: str) -> Any:
    """Build the agents and the first room of a gateway config file.

    Raises:
        ValueError: the file defines no ``rooms:``.
    """
    from praisonaiagents.gateway.config import GatewayConfig

    from praisonai_bot.gateway.server import WebSocketGateway

    cfg = WebSocketGateway.load_gateway_config(config_path)
    rooms_cfg = cfg.get("rooms") or {}
    if not rooms_cfg:
        raise ValueError(f"{config_path} has no 'rooms:' section; add a team to chat with")
    # Only the agent and room builders are used; nothing is started or bound.
    # A fixed token keeps the builder from generating and saving one.
    gw = WebSocketGateway(config=GatewayConfig(auth_token=secrets.token_hex(16)))
    gw._create_agents_from_config(
        cfg.get("agents") or {},
        default_model=(cfg.get("provider") or {}).get("model"),
        guardrails_cfg=(cfg.get("guardrails") or {}).get("registry"),
        mcp_servers_cfg=cfg.get("mcp_servers"),
    )
    first = next(iter(rooms_cfg))
    gw._register_rooms_from_config({first: rooms_cfg[first]})
    return gw._agents[f"room:{first}"]


def make_reply(room: Any, post: TurnPoster) -> Callable[[Any], Awaitable[None]]:
    """Return an ``@aiui.reply`` handler that runs ``room`` per chat session.

    Each session gets its own copy of the room (members are cloned), so two
    browser tabs never share a transcript.
    """
    from praisonai_bot.bots._room import GatewayRoom

    sessions: Dict[Optional[str], Any] = {}

    async def reply(msg: Any) -> None:
        sid = getattr(msg, "session_id", None)
        team = sessions.get(sid)
        if team is None:
            team = sessions[sid] = GatewayRoom(room.config, room.agents, routing=room.routing)
        await team.achat(str(msg), on_turn=post)

    reply.sessions = sessions  # type: ignore[attr-defined]  # one room per session
    return reply
