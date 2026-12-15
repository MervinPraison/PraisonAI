"""Browser team chat: run a gateway config's room in the dashboard chat.

``praisonai-bot claw --config team-chat.yaml`` loads the same file that
``praisonai-bot gateway start --config`` uses, builds its agents and its first
``rooms:`` entry, and shows each member's turn in the chat under that member's
name. No channel tokens are needed: the room runs on its own, without Telegram.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)

# ``(member, text) -> None``: shows one finished turn to the viewer.
TurnPoster = Callable[[str, str], Awaitable[None]]

# Pre-filled first request, so a new visitor can press Enter and watch.
SAMPLE_REQUEST = "Plan a weekend in Cambridge under £300"

# Chat sessions kept in memory; the least recently used one is dropped first.
MAX_SESSIONS = 100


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
    # Only the agent and room builders are used, as `gateway start` calls
    # them; nothing is started or bound. Passing a token keeps the gateway
    # from generating one and saving it to ~/.praisonai/.env.
    gw = WebSocketGateway(config=GatewayConfig(auth_token=secrets.token_hex(16)))
    gw._create_agents_from_config(
        cfg.get("agents") or {},
        default_model=(cfg.get("provider") or {}).get("model"),
        guardrails_cfg=(cfg.get("guardrails") or {}).get("registry"),
        mcp_servers_cfg=cfg.get("mcp_servers"),
    )
    first = next(iter(rooms_cfg))
    if len(rooms_cfg) > 1:
        logger.info("Team chat uses room %r; other rooms are ignored", first)
    gw._register_rooms_from_config({first: rooms_cfg[first]})
    return gw._agents[f"room:{first}"]


def make_reply(room: Any, post: TurnPoster) -> Callable[[Any], Awaitable[None]]:
    """Return an ``@aiui.reply`` handler that runs ``room`` per chat session.

    Each chat session gets its own copy of the room (members are cloned), so
    two browser tabs never share a transcript, and its messages run one at a
    time. A message with no session id gets a fresh room with no history.
    """
    from praisonai_bot.bots._room import GatewayRoom

    sessions: OrderedDict[str, tuple] = OrderedDict()  # id -> (room, lock)

    def fresh() -> Any:
        return GatewayRoom(room.config, room.agents, routing=room.routing)

    async def reply(msg: Any) -> None:
        sid = getattr(msg, "session_id", None)  # aiui MessageContext.session_id
        if not sid:
            await fresh().achat(str(msg), on_turn=post)
            return
        if sid not in sessions:
            sessions[sid] = (fresh(), asyncio.Lock())
            # Drop the least recently used idle sessions; a running one stays,
            # so it never gets a second room with a split history.
            for old in [k for k, (_, held) in sessions.items() if k != sid and not held.locked()]:
                if len(sessions) <= MAX_SESSIONS:
                    break
                del sessions[old]
        sessions.move_to_end(sid)
        team, lock = sessions[sid]
        async with lock:
            await team.achat(str(msg), on_turn=post)

    reply.sessions = sessions  # type: ignore[attr-defined]  # one room per session
    return reply


def build_app(config_path: str) -> Any:
    """Configure the dashboard for the team in ``config_path``; return the app.

    Raises:
        SystemExit: the file is missing, invalid or has no ``rooms:``.
    """
    import os

    import praisonaiui as aiui

    from praisonai_bot.integration.host_app import configure_host, create_host_app

    try:
        room = load_team(config_path)
    except (OSError, ValueError) as exc:  # missing file, no rooms:, invalid config
        raise SystemExit(f"Cannot open the team chat: {exc}") from None
    members = ", ".join(m.capitalize() for m in room.config.roster)

    configure_host(pages=["chat"], title="PraisonAI team chat", layout="chat")

    async def post_turn(member: str, text: str) -> None:
        await aiui.Message(content=text, author=member.capitalize()).send()

    aiui.reply(make_reply(room, post_turn))

    @aiui.starters
    def _starters():
        return [{"label": SAMPLE_REQUEST, "message": SAMPLE_REQUEST}]

    @aiui.welcome
    async def _welcome():
        await aiui.say(
            f"Your team: {members}. Ask for something and watch them take turns. "
            "Want this in your Telegram group? Setup steps are at the top of "
            f"{os.path.basename(config_path)}."
        )

    return create_host_app()
