"""Browser team chat: run a gateway config's room in the dashboard chat.

``praisonai-bot dashboard --config team-chat.yaml`` loads the same file that
``praisonai-bot gateway start --config`` uses, builds its agents and its first
``rooms:`` entry, and shows each member's turn in the chat under that member's
name. No channel tokens are needed: the room runs on its own, without Telegram.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import secrets
import shlex
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)

# ``(member, text) -> None``: shows one finished turn to the viewer.
TurnPoster = Callable[[str, str], Awaitable[None]]

# Pre-filled first request, so a new visitor can press Enter and watch.
SAMPLE_REQUEST = "Plan a weekend in Cambridge under £300"

# The example config this sample request suits.
EXAMPLE_CONFIG = "team-chat.yaml"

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
    # them; no server is bound. MCP servers named in an agent's tools start
    # as they do under `gateway start` and are closed when the process exits.
    # Passing a token keeps the gateway from saving one to ~/.praisonai/.env.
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
    if gw._mcp_pool:
        atexit.register(_close_mcp, list(gw._mcp_pool.values()))
    return gw._agents[f"room:{first}"]


def _close_mcp(clients: list) -> None:
    for client in clients:
        try:
            client.shutdown()
        except Exception:  # exiting anyway; one bad client must not stop the rest
            logger.debug("Failed to shut down an MCP client", exc_info=True)


def display_name(member: str) -> str:
    """``code_reviewer`` -> ``Code reviewer``."""
    return member.replace("_", " ").replace("-", " ").capitalize()


def make_reply(room: Any, post: TurnPoster) -> Callable[[Any], Awaitable[None]]:
    """Return an ``@aiui.reply`` handler that runs ``room`` per chat session.

    Each chat session gets its own copy of the room (members are cloned), so
    two browser tabs never share a transcript, and its messages run one at a
    time. A message with no session id gets a fresh room with no history.
    """
    from praisonai_bot.bots._room import GatewayRoom

    sessions: OrderedDict[str, tuple] = OrderedDict()  # id -> (room, lock)
    busy: dict[str, int] = {}  # id -> requests running or waiting on its lock

    def fresh() -> Any:
        return GatewayRoom(
            room.config, room.agents, routing=room.routing, execution_policy=room.execution_policy
        )

    async def run(team: Any, text: str) -> None:
        spoke = False

        async def turn(member: str, content: str) -> None:
            nonlocal spoke
            spoke = True
            await post(member, content)

        await team.achat(text, on_turn=turn)
        if not spoke:  # every member passed: say so instead of showing nothing
            await post("team", "_The team had nothing to add._")

    async def reply(msg: Any) -> None:
        sid = getattr(msg, "session_id", None)  # aiui MessageContext.session_id
        if not sid:
            logger.debug("Team chat message has no session id; it runs without history")
            await run(fresh(), str(msg))
            return
        if sid not in sessions:
            sessions[sid] = (fresh(), asyncio.Lock())
            trim(sid)
        sessions.move_to_end(sid)
        team, lock = sessions[sid]
        busy[sid] = busy.get(sid, 0) + 1
        try:
            async with lock:
                await run(team, str(msg))
        finally:
            busy[sid] -= 1
            if not busy[sid]:
                del busy[sid]
            trim(sid)  # a burst of busy sessions may have pushed past the limit

    def trim(keep: str) -> None:
        # Drop the least recently used idle sessions. A session with a request
        # running or waiting stays, so it never gets a second room with a
        # split history.
        for old in [k for k in sessions if k != keep and k not in busy]:
            if len(sessions) <= MAX_SESSIONS:
                break
            del sessions[old]

    reply.sessions = sessions  # type: ignore[attr-defined]  # one room per session
    return reply


def build_app(config_path: str) -> Any:
    """Configure the dashboard for the team in ``config_path``; return the app.

    Raises:
        SystemExit: the team cannot be built from the file (missing, invalid
            YAML or config, or no ``rooms:``); the message says why.
    """
    import os

    import yaml

    try:
        room = load_team(config_path)
    except (ImportError, OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        # Missing file, bad YAML or config, no rooms:: one line, no traceback
        # (the traceback is kept at debug level in case it is a real bug).
        logger.debug("Team chat config failed to load", exc_info=True)
        raise SystemExit(f"Cannot open the team chat from {config_path}: {exc}") from None
    members = ", ".join(display_name(m) for m in room.config.roster)
    name = os.path.basename(config_path)

    import praisonaiui as aiui

    from praisonai_bot.integration.host_app import configure_host, create_host_app

    configure_host(pages=["chat"], title="PraisonAI team chat", layout="chat")

    async def post_turn(member: str, text: str) -> None:
        await aiui.Message(content=text, author=display_name(member)).send()

    aiui.reply(make_reply(room, post_turn))

    if name == EXAMPLE_CONFIG:  # the sample request fits the example team only

        @aiui.starters
        def _starters():
            return [{"label": SAMPLE_REQUEST, "message": SAMPLE_REQUEST}]

    # Quoted for the shell the user will paste it into. Windows paths cannot
    # contain '"', so double quotes always hold (cmd.exe has no '...').
    shown_path = f'"{config_path}"' if os.name == "nt" else shlex.quote(config_path)

    @aiui.welcome
    async def _welcome():
        await aiui.say(
            f"Your team: {members}. Ask for something and watch them take turns. "
            f"To run it in Telegram: praisonai-bot gateway start --config {shown_path}"
        )

    return create_host_app()
