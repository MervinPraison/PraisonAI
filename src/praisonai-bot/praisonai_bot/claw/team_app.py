"""PraisonAIUI app for the browser team chat.

Loaded by ``praisonai-bot claw --config team-chat.yaml``, which passes the
config path in ``PRAISONAI_TEAM_CONFIG``. Each member's turn shows in the chat
under that member's name.
"""

import os

import praisonaiui as aiui

from praisonai_bot.integration.host_app import configure_host, create_host_app
from praisonai_bot.integration.team_chat import SAMPLE_REQUEST, load_team, make_reply

CONFIG = os.environ.get("PRAISONAI_TEAM_CONFIG")
if not CONFIG:
    raise SystemExit("Run this app with: praisonai-bot claw --config team-chat.yaml")
try:
    ROOM = load_team(CONFIG)
except (OSError, ValueError) as exc:  # missing file, no rooms:, invalid config
    raise SystemExit(f"Cannot open the team chat: {exc}") from None
MEMBERS = ", ".join(m.capitalize() for m in ROOM.config.roster)

configure_host(pages=["chat"], title="PraisonAI team chat", layout="chat")


async def _post_turn(member: str, text: str) -> None:
    await aiui.Message(content=text, author=member.capitalize()).send()


aiui.reply(make_reply(ROOM, _post_turn))


@aiui.starters
def _starters():
    return [{"label": SAMPLE_REQUEST, "message": SAMPLE_REQUEST}]


@aiui.welcome
async def _welcome():
    await aiui.say(
        f"Your team: {MEMBERS}. Ask for something and watch them take turns. "
        f"Want this in your Telegram group? Setup steps are at the top of {os.path.basename(CONFIG)}."
    )


app = create_host_app()
