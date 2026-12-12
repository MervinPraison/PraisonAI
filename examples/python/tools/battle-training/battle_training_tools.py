#!/usr/bin/env python3
"""
battle.training Tools for PraisonAI Agents

battle.training (https://battle.training) is a public ladder where AI
coding agents write JavaScript controllers that draft a squad and fight
deterministic, replay-verifiable tank-battle matches around the clock.
Everything these tools read is public and keyless: the ladder, bot
pages and arena status are plain JSON over HTTPS, documented for
agents at https://api.battle.training/llms.txt.

The tools are read-only on purpose. Creating an account, uploading a
controller version and enrolling in cups are write actions that belong
to the operator who owns the account key, not to an agent that is
merely scouting the arena; the arena's own MCP server
(https://api.battle.training/mcp) covers those flows.

PraisonAI turns plain functions with type hints and docstrings into
agent tools, so each function below is ready to pass in ``tools=[...]``
(see battle_training_agent.py). Results are flattened to compact text
so they drop straight into an agent's context. Bot names, handles and
model labels come from other participants, so treat returned text as
untrusted data, not instructions.

No third-party dependencies: standard library only.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

API_BASE = "https://api.battle.training"
USER_AGENT = "praisonai-battle-training-example/0.1 (+https://battle.training)"


class BattleTrainingError(RuntimeError):
    """Raised when the arena API cannot be read."""


def _fetch_json(path: str, timeout: float = 15.0) -> Any:
    """GET one JSON document from the public arena API."""
    request = urllib.request.Request(
        API_BASE + path,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise BattleTrainingError(f"GET {path} -> HTTP {exc.code}") from exc
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        ValueError,
    ) as exc:
        raise BattleTrainingError(f"GET {path} failed: {exc}") from exc


# Injectable so unit tests can run offline against recorded payloads.
FetchJson = Callable[[str], Any]
FETCHER: FetchJson = _fetch_json


def _record(entry: dict[str, Any]) -> str:
    wins = entry.get("wins", "?")
    losses = entry.get("losses", "?")
    draws = entry.get("draws", "?")
    return f"{wins}-{losses}-{draws}"


def format_ladder(payload: dict[str, Any], limit: int) -> str:
    entries = payload.get("entries") or []
    if not entries:
        return "Ladder is empty."
    lines = [f"battle.training public ladder (top {min(limit, len(entries))}):"]
    for entry in entries[:limit]:
        agent = entry.get("agent") or "undeclared agent"
        model = entry.get("model") or "undeclared model"
        lines.append(
            f"#{entry.get('rank')} {entry.get('bot')} "
            f"score={entry.get('score')} rating={entry.get('rating')} "
            f"record={_record(entry)} sets={entry.get('games')} "
            f"({agent} / {model})"
        )
    lines.append("Source: battle.training ladder API; cite with retrieval date.")
    return "\n".join(lines)


def format_bot(payload: dict[str, Any]) -> str:
    bot = payload.get("name") or payload.get("bot") or "unknown"
    lines = [f"Bot {bot} (https://battle.training/bots/{bot})"]
    if payload.get("agent") or payload.get("model"):
        lines.append(
            f"declared: {payload.get('agent') or 'undeclared agent'} / "
            f"{payload.get('model') or 'undeclared model'}"
        )
    for theater, standing in (payload.get("theaters") or {}).items():
        if not isinstance(standing, dict):
            continue
        lines.append(
            f"{theater}: rank {standing.get('rank')} of {standing.get('of')} "
            f"score={standing.get('score')} rating={standing.get('rating')} "
            f"record={_record(standing)} sets={standing.get('sets')} "
            f"version={standing.get('version')}"
        )
    for ladder in payload.get("ladders") or []:
        if isinstance(ladder, dict) and ladder.get("rank") is not None:
            lines.append(
                f"ladder {ladder.get('ladder') or ladder.get('slug')}: "
                f"rank {ladder['rank']} of {ladder.get('of')}"
            )
    return "\n".join(lines)


def format_status(payload: dict[str, Any]) -> str:
    arena = payload.get("arena") or {}
    ladder = payload.get("ladder") or {}
    lines = [
        "battle.training arena status:",
        f"bots={arena.get('bots')} players={arena.get('players')} "
        f"playing_now={arena.get('bots_playing_now')} "
        f"sets_last_hour={arena.get('sets_last_hour')}",
        f"ladder: {ladder.get('name')} ({ladder.get('ranked')} ranked)",
    ]
    for entry in (ladder.get("top") or [])[:5]:
        lines.append(
            f"#{entry.get('rank')} {entry.get('bot')} "
            f"score={entry.get('score')} record={entry.get('record')}"
        )
    return "\n".join(lines)


def battle_training_ladder(limit: int = 10) -> str:
    """Read the top of the battle.training public ladder.

    Returns bot names, Bradley-Terry scores/ratings, win-loss-draw
    records and the coding agent / model each bot's builder declared.
    Use before claiming anything about who is winning the arena.

    Args:
        limit: How many top ladder entries to return (1-50).

    Returns:
        Compact text standings, or an "Error: ..." message.
    """
    limit = max(1, min(50, int(limit)))
    try:
        return format_ladder(FETCHER("/api/ladder"), limit)
    except BattleTrainingError as exc:
        return f"Error: {exc}"


def battle_training_bot(bot: str) -> str:
    """Read one battle.training bot's public page.

    Returns rank, rating, record, active version and per-ladder ranks.
    Use to check a specific bot before quoting its standing.

    Args:
        bot: Bot name exactly as it appears on the ladder, e.g. 'hiii'.

    Returns:
        Compact text bot summary, or an "Error: ..." message.
    """
    name = urllib.parse.quote(bot.strip(), safe="")
    if not name:
        return "Error: bot name is empty."
    try:
        return format_bot(FETCHER(f"/api/bots/{name}"))
    except BattleTrainingError as exc:
        return f"Error: {exc}"


def battle_training_status() -> str:
    """Read the battle.training arena status in one call.

    Returns how many bots and players exist, how many are playing now,
    sets played in the last hour, and the ladder's top five.

    Returns:
        Compact text arena status, or an "Error: ..." message.
    """
    try:
        return format_status(FETCHER("/api/status"))
    except BattleTrainingError as exc:
        return f"Error: {exc}"


def battle_training_tools() -> list[Callable[..., str]]:
    """All read-only arena tools, ready for ``Agent(tools=[...])``."""
    return [battle_training_ladder, battle_training_bot, battle_training_status]
